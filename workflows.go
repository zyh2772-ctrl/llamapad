package main

import (
	"fmt"
	"path/filepath"
	"strings"
	"time"

	tea "github.com/charmbracelet/bubbletea"
)

type workflowDef struct {
	Name      string       `json:"name"`
	CreatedAt string       `json:"created_at"`
	Instances []LaunchSpec `json:"instances"`
}

type benchmarkContext struct {
	CreatedAt    string               `json:"created_at"`
	ModelPath    string               `json:"model_path"`
	TemplateKey  string               `json:"template_key"`
	TemplateName string               `json:"template_name"`
	Spec         LaunchSpec           `json:"spec"`
	Result       benchmarkMeasurement `json:"result"`
}

func makeBenchmarkContext(inst managedInstance, result benchmarkMeasurement, now time.Time) benchmarkContext {
	return benchmarkContext{
		CreatedAt:    now.Format(time.RFC3339),
		ModelPath:    inst.ModelPath,
		TemplateKey:  result.TemplateKey,
		TemplateName: result.TemplateName,
		Spec:         inst.Spec,
		Result:       result,
	}
}

func benchmarkContextKey(modelPath, templateKey string) string {
	return strings.TrimSpace(modelPath) + "::" + strings.TrimSpace(templateKey)
}

func (m *model) saveBenchmarkContext(context benchmarkContext) {
	if strings.TrimSpace(context.ModelPath) == "" || strings.TrimSpace(context.TemplateKey) == "" {
		return
	}
	filtered := make([]benchmarkContext, 0, len(m.cfg.BenchmarkContexts)+1)
	key := benchmarkContextKey(context.ModelPath, context.TemplateKey)
	for _, existing := range m.cfg.BenchmarkContexts {
		if benchmarkContextKey(existing.ModelPath, existing.TemplateKey) == key {
			continue
		}
		filtered = append(filtered, existing)
	}
	filtered = append(filtered, context)
	if len(filtered) > 20 {
		filtered = filtered[len(filtered)-20:]
	}
	m.cfg.BenchmarkContexts = filtered
	saveConfig(m.currentConfig())
}

func (m *model) latestBenchmarkContext(modelPath, templateKey string) (benchmarkContext, bool) {
	key := benchmarkContextKey(modelPath, templateKey)
	for i := len(m.cfg.BenchmarkContexts) - 1; i >= 0; i-- {
		context := m.cfg.BenchmarkContexts[i]
		if benchmarkContextKey(context.ModelPath, context.TemplateKey) == key {
			return context, true
		}
	}
	return benchmarkContext{}, false
}

func (m *model) applyBenchmarkContext(context benchmarkContext) {
	m.inputs.model.SetValue(context.Spec.ModelPath)
	m.inputs.host.SetValue(context.Spec.Host)
	m.inputs.port.SetValue(context.Spec.Port)
	m.inputs.ngl.SetValue(context.Spec.NGL)
	m.inputs.parallel.SetValue(context.Spec.Parallel)
	m.inputs.batchSize.SetValue(context.Spec.BatchSize)
	m.inputs.ubatchSize.SetValue(context.Spec.UBatchSize)
	m.inputs.threads.SetValue(context.Spec.Threads)
	m.inputs.threadsBatch.SetValue(context.Spec.ThreadsBatch)
	m.inputs.cacheTypeK.SetValue(normalizeCacheTypeSelection(context.Spec.CacheTypeK))
	m.inputs.cacheTypeV.SetValue(normalizeCacheTypeSelection(context.Spec.CacheTypeV))
	m.inputs.stopSequence.SetValue(context.Spec.StopSequence)
	m.inputs.temperature.SetValue(context.Spec.Temperature)
	m.inputs.topK.SetValue(context.Spec.TopK)
	m.inputs.topP.SetValue(context.Spec.TopP)
	m.inputs.repeatPenalty.SetValue(context.Spec.RepeatPenalty)
	m.launchMode = normalizeLaunchMode(context.Spec.LaunchMode)
	for i, size := range ctxSizes {
		if size == context.Spec.CtxSize {
			m.ctxIndex = i
			break
		}
	}
	m.overflowMode = context.Spec.OverflowMode
	m.swaFull = context.Spec.SWAFull
	m.flashAttn = context.Spec.FlashAttn
	for i, preset := range benchmarkPresets {
		if preset.Key == context.TemplateKey {
			m.benchmarkPresetIndex = i
			break
		}
	}
	m.syncModelIndex()
}

func (m *model) replayLatestBenchmarkContext() tea.Cmd {
	modelPath := strings.TrimSpace(m.inputs.model.Value())
	if modelPath == "" {
		m.err = "请选择模型后再复跑 benchmark 条件"
		return nil
	}
	preset := m.currentBenchmarkPreset()
	context, ok := m.latestBenchmarkContext(modelPath, preset.Key)
	if !ok {
		m.err = "当前没有可复跑的 benchmark 历史条件"
		return nil
	}
	m.applyBenchmarkContext(context)
	m.err = ""
	m.logLines = append(m.logLines, "", fmt.Sprintf("已恢复最近 benchmark 条件：%s", context.TemplateName), fmt.Sprintf("参数：%s", context.Result.Config.summary()))
	m.viewport.SetContent(strings.Join(m.logLines, "\n"))
	m.viewport.GotoBottom()
	if inst := m.selectedRunningInstance(); inst != nil && strings.TrimSpace(inst.ModelPath) == strings.TrimSpace(modelPath) {
		m.benchmarkResults = map[int]benchmarkMeasurement{}
		m.benchmarkQueue = nil
		return m.startBenchmarkFor(inst.ID)
	}
	return nil
}

func makeWorkflowName(instances []managedInstance, now time.Time) string {
	if len(instances) == 0 {
		return "workflow-" + now.Format("20060102-150405")
	}
	base := strings.TrimSuffix(filepath.Base(instances[0].ModelPath), filepath.Ext(instances[0].ModelPath))
	base = sanitizeLogName(base)
	if len(instances) == 1 {
		return fmt.Sprintf("%s-%s", base, now.Format("20060102-150405"))
	}
	return fmt.Sprintf("%s-plus-%d-%s", base, len(instances)-1, now.Format("20060102-150405"))
}

func (m *model) saveCurrentInstancesAsWorkflow() (string, error) {
	var running []managedInstance
	for _, inst := range m.instances {
		if inst.cmd != nil {
			running = append(running, inst)
		}
	}
	if len(running) == 0 {
		return "", fmt.Errorf("当前没有运行中的实例可保存")
	}
	name := makeWorkflowName(running, time.Now())
	workflow := workflowDef{
		Name:      name,
		CreatedAt: time.Now().Format(time.RFC3339),
		Instances: make([]LaunchSpec, 0, len(running)),
	}
	for _, inst := range running {
		workflow.Instances = append(workflow.Instances, inst.Spec)
	}
	m.cfg.Workflows = append(m.cfg.Workflows, workflow)
	saveConfig(m.currentConfig())
	return name, nil
}

func (m *model) removeWorkflow(index int) {
	if index < 0 || index >= len(m.cfg.Workflows) {
		return
	}
	m.cfg.Workflows = append(m.cfg.Workflows[:index], m.cfg.Workflows[index+1:]...)
	saveConfig(m.currentConfig())
}

func (m *model) launchWorkflow(index int) tea.Cmd {
	if index < 0 || index >= len(m.cfg.Workflows) {
		return nil
	}
	workflow := m.cfg.Workflows[index]
	var cmds []tea.Cmd
	m.logLines = append(m.logLines, "", fmt.Sprintf("开始启动工作流：%s（%d 个实例）", workflow.Name, len(workflow.Instances)))
	for _, spec := range workflow.Instances {
		if cmd := m.launchSpec(spec); cmd != nil {
			cmds = append(cmds, cmd)
		}
	}
	m.viewport.SetContent(strings.Join(m.logLines, "\n"))
	m.viewport.GotoBottom()
	return tea.Batch(cmds...)
}
