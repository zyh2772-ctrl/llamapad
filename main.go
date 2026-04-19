package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/mattn/go-runewidth"
)

// --- Config persistence ---

const configFile = "config.json"

type config struct {
	Model                   string                            `json:"model"`
	LaunchMode              string                            `json:"launch_mode"`
	Host                    string                            `json:"host"`
	Port                    string                            `json:"port"`
	NGL                     string                            `json:"ngl"`
	Parallel                string                            `json:"parallel"`
	BatchSize               string                            `json:"batch_size"`
	UBatchSize              string                            `json:"ubatch_size"`
	Threads                 string                            `json:"threads"`
	ThreadsBatch            string                            `json:"threads_batch"`
	CacheTypeK              string                            `json:"cache_type_k"`
	CacheTypeV              string                            `json:"cache_type_v"`
	Temp                    string                            `json:"temp"`
	TopK                    string                            `json:"top_k"`
	TopP                    string                            `json:"top_p"`
	RepeatPenalty           string                            `json:"repeat_penalty"`
	StopSequence            string                            `json:"stop_sequence"`
	CtxIndex                int                               `json:"ctx_index"`
	OverflowMode            string                            `json:"overflow_mode"`
	SWAFull                 bool                              `json:"swa_full"`
	FlashAttn               bool                              `json:"flash_attn"`
	Favorites               []string                          `json:"favorites"`
	Profiles                map[string]modelProfile           `json:"profiles,omitempty"`
	AutotuneRecommendations map[string]autotuneRecommendation `json:"autotune_recommendations,omitempty"`
	BenchmarkContexts       []benchmarkContext                `json:"benchmark_contexts,omitempty"`
	Workflows               []workflowDef                     `json:"workflows,omitempty"`
}

type modelProfile struct {
	LaunchMode    string `json:"launch_mode"`
	Host          string `json:"host"`
	Port          string `json:"port"`
	NGL           string `json:"ngl"`
	Parallel      string `json:"parallel"`
	BatchSize     string `json:"batch_size"`
	UBatchSize    string `json:"ubatch_size"`
	Threads       string `json:"threads"`
	ThreadsBatch  string `json:"threads_batch"`
	CacheTypeK    string `json:"cache_type_k"`
	CacheTypeV    string `json:"cache_type_v"`
	Temp          string `json:"temp"`
	TopK          string `json:"top_k"`
	TopP          string `json:"top_p"`
	RepeatPenalty string `json:"repeat_penalty"`
	StopSequence  string `json:"stop_sequence"`
	CtxIndex      int    `json:"ctx_index"`
	OverflowMode  string `json:"overflow_mode"`
	SWAFull       bool   `json:"swa_full"`
	FlashAttn     bool   `json:"flash_attn"`
}

var ctxSizes = []int{2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144}

var cacheTypeOptions = []string{"f16", "bf16", "f32", "q8_0", "q5_0", "q5_1", "q4_0", "q4_1", "iq4_nl"}

const (
	launchModeStandard = "standard"
	launchModeMinimal  = "minimal"
)

func configPath() string {
	wd, err := os.Getwd()
	if err == nil {
		return filepath.Join(wd, configFile)
	}
	return configFile
}

func configRootPath() string {
	return filepath.Dir(configPath())
}

func defaultConfig() config {
	return config{
		LaunchMode:              launchModeStandard,
		Host:                    "0.0.0.0",
		Port:                    "11434",
		NGL:                     "auto",
		Parallel:                "auto",
		BatchSize:               "auto",
		UBatchSize:              "auto",
		Threads:                 "auto",
		ThreadsBatch:            "auto",
		CacheTypeK:              "f16",
		CacheTypeV:              "f16",
		CtxIndex:                4, // 32768
		OverflowMode:            "shift",
		SWAFull:                 false,
		FlashAttn:               true,
		Profiles:                map[string]modelProfile{},
		AutotuneRecommendations: map[string]autotuneRecommendation{},
		BenchmarkContexts:       []benchmarkContext{},
	}
}

func modelProfileFromConfig(cfg config) modelProfile {
	return modelProfile{
		LaunchMode:    cfg.LaunchMode,
		Host:          cfg.Host,
		Port:          cfg.Port,
		NGL:           cfg.NGL,
		Parallel:      cfg.Parallel,
		BatchSize:     cfg.BatchSize,
		UBatchSize:    cfg.UBatchSize,
		Threads:       cfg.Threads,
		ThreadsBatch:  cfg.ThreadsBatch,
		CacheTypeK:    cfg.CacheTypeK,
		CacheTypeV:    cfg.CacheTypeV,
		Temp:          cfg.Temp,
		TopK:          cfg.TopK,
		TopP:          cfg.TopP,
		RepeatPenalty: cfg.RepeatPenalty,
		StopSequence:  cfg.StopSequence,
		CtxIndex:      cfg.CtxIndex,
		OverflowMode:  cfg.OverflowMode,
		SWAFull:       cfg.SWAFull,
		FlashAttn:     cfg.FlashAttn,
	}
}

func applyProfileToConfig(cfg *config, profile modelProfile) {
	cfg.Host = profile.Host
	cfg.LaunchMode = normalizeLaunchMode(profile.LaunchMode)
	cfg.Port = profile.Port
	cfg.NGL = profile.NGL
	cfg.Parallel = profile.Parallel
	cfg.BatchSize = profile.BatchSize
	cfg.UBatchSize = profile.UBatchSize
	cfg.Threads = profile.Threads
	cfg.ThreadsBatch = profile.ThreadsBatch
	cfg.CacheTypeK = profile.CacheTypeK
	cfg.CacheTypeV = profile.CacheTypeV
	cfg.Temp = profile.Temp
	cfg.TopK = profile.TopK
	cfg.TopP = profile.TopP
	cfg.RepeatPenalty = profile.RepeatPenalty
	cfg.StopSequence = profile.StopSequence
	cfg.CtxIndex = profile.CtxIndex
	cfg.OverflowMode = profile.OverflowMode
	cfg.SWAFull = profile.SWAFull
	cfg.FlashAttn = profile.FlashAttn
}

func normalizeConfig(cfg config) config {
	defaults := defaultConfig()
	if cfg.Host == "" {
		cfg.Host = defaults.Host
	}
	cfg.LaunchMode = normalizeLaunchMode(cfg.LaunchMode)
	if cfg.Port == "" {
		cfg.Port = defaults.Port
	}
	if cfg.NGL == "" {
		cfg.NGL = defaults.NGL
	}
	if cfg.Parallel == "" {
		cfg.Parallel = defaults.Parallel
	}
	if cfg.BatchSize == "" {
		cfg.BatchSize = defaults.BatchSize
	}
	if cfg.UBatchSize == "" {
		cfg.UBatchSize = defaults.UBatchSize
	}
	if cfg.Threads == "" {
		cfg.Threads = defaults.Threads
	}
	if cfg.ThreadsBatch == "" {
		cfg.ThreadsBatch = defaults.ThreadsBatch
	}
	if cfg.CacheTypeK == "" {
		cfg.CacheTypeK = defaults.CacheTypeK
	}
	if cfg.CacheTypeV == "" {
		cfg.CacheTypeV = defaults.CacheTypeV
	}
	if cfg.OverflowMode == "" {
		cfg.OverflowMode = defaults.OverflowMode
	}
	if cfg.CtxIndex < 0 || cfg.CtxIndex >= len(ctxSizes) {
		cfg.CtxIndex = defaults.CtxIndex
	}
	if cfg.Profiles == nil {
		cfg.Profiles = map[string]modelProfile{}
	}
	if cfg.AutotuneRecommendations == nil {
		cfg.AutotuneRecommendations = map[string]autotuneRecommendation{}
	}
	if cfg.BenchmarkContexts == nil {
		cfg.BenchmarkContexts = []benchmarkContext{}
	}
	for key, profile := range cfg.Profiles {
		profile.LaunchMode = normalizeLaunchMode(profile.LaunchMode)
		if profile.Host == "" {
			profile.Host = cfg.Host
		}
		if profile.Port == "" {
			profile.Port = cfg.Port
		}
		if profile.NGL == "" {
			profile.NGL = defaults.NGL
		}
		if profile.Parallel == "" {
			profile.Parallel = defaults.Parallel
		}
		if profile.BatchSize == "" {
			profile.BatchSize = defaults.BatchSize
		}
		if profile.UBatchSize == "" {
			profile.UBatchSize = defaults.UBatchSize
		}
		if profile.Threads == "" {
			profile.Threads = defaults.Threads
		}
		if profile.ThreadsBatch == "" {
			profile.ThreadsBatch = defaults.ThreadsBatch
		}
		profile.CacheTypeK = normalizeCacheTypeSelection(profile.CacheTypeK)
		profile.CacheTypeV = normalizeCacheTypeSelection(profile.CacheTypeV)
		if profile.OverflowMode == "" {
			profile.OverflowMode = defaults.OverflowMode
		}
		if profile.CtxIndex < 0 || profile.CtxIndex >= len(ctxSizes) {
			profile.CtxIndex = defaults.CtxIndex
		}
		cfg.Profiles[key] = profile
	}
	if cfg.Model != "" {
		if _, ok := cfg.Profiles[cfg.Model]; !ok {
			cfg.Profiles[cfg.Model] = modelProfileFromConfig(cfg)
		}
	}
	cfg.CacheTypeK = normalizeCacheTypeSelection(cfg.CacheTypeK)
	cfg.CacheTypeV = normalizeCacheTypeSelection(cfg.CacheTypeV)
	return cfg
}

func loadConfig() config {
	cfg := defaultConfig()
	data, err := os.ReadFile(configPath())
	if err != nil {
		return cfg
	}
	_ = json.Unmarshal(data, &cfg)
	return normalizeConfig(cfg)
}

func saveConfig(cfg config) {
	cfg = normalizeConfig(cfg)
	p := configPath()
	_ = os.MkdirAll(filepath.Dir(p), 0o755)
	data, _ := json.MarshalIndent(cfg, "", "  ")
	_ = os.WriteFile(p, data, 0o644)
}

// --- Messages ---

type logLineMsg string
type processExitMsg struct {
	instanceID int
	err        error
}
type modelsScannedMsg struct{ models []discoveredModel }
type modelMetadataMsg struct {
	path string
	meta modelMetadata
	err  error
}
type healthCheckMsg struct {
	instanceID int
	ready      bool
	status     string
	lines      []string
	modelIDs   []string
	err        error
}

type managedInstance struct {
	ID             int
	ModelPath      string
	DisplayName    string
	BackendModelID string
	Spec           LaunchSpec
	Host           string
	Port           string
	LogPath        string
	Status         string
	HealthStatus   string
	Benchmark      string
	Validation     runtimeValidation
	PID            int
	StartedAt      time.Time
	cmd            *exec.Cmd
}

// --- Focus fields ---

const (
	fieldModel = iota
	fieldHost
	fieldPort
	fieldNGL
	fieldParallel
	fieldBatchSize
	fieldUBatchSize
	fieldThreads
	fieldThreadsBatch
	fieldCacheTypeK
	fieldCacheTypeV
	fieldStopSequence
	fieldTemp
	fieldTopK
	fieldTopP
	fieldRepeatPenalty
	fieldLaunchMode
	fieldCtx
	fieldOverflowMode
	fieldSWAFull
	fieldFlashAttn
	fieldBenchmarkPreset
	fieldInstances
	fieldLaunch
	fieldStop
	fieldCount
)

// --- Styles ---

var (
	titleStyle    = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("39"))
	labelStyle    = lipgloss.NewStyle().Width(16).Foreground(lipgloss.Color("245"))
	activeLabel   = lipgloss.NewStyle().Width(16).Foreground(lipgloss.Color("39")).Bold(true)
	toggleOn      = lipgloss.NewStyle().Foreground(lipgloss.Color("42")).Bold(true)
	toggleOff     = lipgloss.NewStyle().Foreground(lipgloss.Color("241"))
	btnStyle      = lipgloss.NewStyle().Padding(0, 2).Background(lipgloss.Color("236")).Foreground(lipgloss.Color("252"))
	btnActive     = lipgloss.NewStyle().Padding(0, 2).Background(lipgloss.Color("39")).Foreground(lipgloss.Color("0")).Bold(true)
	btnDanger     = lipgloss.NewStyle().Padding(0, 2).Background(lipgloss.Color("196")).Foreground(lipgloss.Color("0")).Bold(true)
	btnDisabled   = lipgloss.NewStyle().Padding(0, 2).Background(lipgloss.Color("236")).Foreground(lipgloss.Color("240"))
	statusRunning = lipgloss.NewStyle().Foreground(lipgloss.Color("42")).Bold(true)
	statusStopped = lipgloss.NewStyle().Foreground(lipgloss.Color("241"))
	errorStyle    = lipgloss.NewStyle().Foreground(lipgloss.Color("196")).Bold(true)
	logBorder     = lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).BorderForeground(lipgloss.Color("236"))
	helpStyle     = lipgloss.NewStyle().Foreground(lipgloss.Color("241"))
	favStyle      = lipgloss.NewStyle().Foreground(lipgloss.Color("214"))
	hintStyle     = lipgloss.NewStyle().Foreground(lipgloss.Color("241")).Italic(true)
	warnStyle     = lipgloss.NewStyle().Foreground(lipgloss.Color("214")).Bold(true)
)

// --- Model ---

type model struct {
	inputs            formInputs
	ctxIndex          int
	launchMode        string
	overflowMode      string
	swaFull           bool
	flashAttn         bool
	focus             int
	viewport          viewport.Model
	logLines          []string
	mu                sync.Mutex
	err               string
	cfg               config
	width             int
	height            int
	systemMemoryBytes uint64
	program           *tea.Program
	favorites         []string
	showFavs          bool
	favCursor         int
	showWorkflows     bool
	workflowCursor    int
	activeModelPath   string
	currentMMProjPath string
	profileLoaded     bool

	// Autoloaded models
	localModels          []discoveredModel
	modelIndex           int // -1 = custom/typed, 0..n = index into localModels
	modelsLoading        bool
	metadata             modelMetadata
	metadataPath         string
	metadataErr          string
	metadataLoading      bool
	instances            []managedInstance
	selectedInstance     int
	nextInstanceID       int
	instanceLoggers      map[int]*instanceLogger
	benchmarkQueue       []int
	benchmarkActive      bool
	benchmarkPresetIndex int
	benchmarkResults     map[int]benchmarkMeasurement
	autotuneActive       bool
	autotuneSession      *autotuneSession
	showPlayground       bool
	playgroundInput      textinput.Model
	playgroundOutput     string
	playgroundBusy       bool
}

type formInputs struct {
	model         textinput.Model
	host          textinput.Model
	port          textinput.Model
	ngl           textinput.Model
	parallel      textinput.Model
	batchSize     textinput.Model
	ubatchSize    textinput.Model
	threads       textinput.Model
	threadsBatch  textinput.Model
	cacheTypeK    textinput.Model
	cacheTypeV    textinput.Model
	stopSequence  textinput.Model
	temperature   textinput.Model
	topK          textinput.Model
	topP          textinput.Model
	repeatPenalty textinput.Model
}

func wrapHelpSegment(text string, maxWidth int) []string {
	if maxWidth <= 0 || runewidth.StringWidth(text) <= maxWidth {
		return []string{text}
	}

	var lines []string
	var current strings.Builder
	currentWidth := 0

	flush := func() {
		if current.Len() == 0 {
			return
		}
		lines = append(lines, strings.TrimRight(current.String(), " "))
		current.Reset()
		currentWidth = 0
	}

	for _, r := range text {
		if r == '\n' {
			flush()
			continue
		}

		runeWidth := runewidth.RuneWidth(r)
		if currentWidth > 0 && currentWidth+runeWidth > maxWidth {
			flush()
			if r == ' ' {
				continue
			}
		}

		current.WriteRune(r)
		currentWidth += runeWidth
	}

	flush()
	if len(lines) == 0 {
		return []string{text}
	}

	return lines
}

func renderWrappedHelpLine(help string, maxWidth int) string {
	const prefix = "  "

	availableWidth := maxWidth - runewidth.StringWidth(prefix)
	if availableWidth < 12 {
		availableWidth = 12
	}

	segments := strings.Split(help, "  ")
	lines := make([]string, 0, len(segments))
	current := ""

	var appendSegment func(string)
	appendSegment = func(segment string) {
		segment = strings.TrimSpace(segment)
		if segment == "" {
			return
		}

		if current == "" {
			wrapped := wrapHelpSegment(segment, availableWidth)
			if len(wrapped) == 1 {
				current = wrapped[0]
				return
			}

			lines = append(lines, wrapped[:len(wrapped)-1]...)
			current = wrapped[len(wrapped)-1]
			return
		}

		candidate := current + "  " + segment
		if runewidth.StringWidth(candidate) <= availableWidth {
			current = candidate
			return
		}

		lines = append(lines, current)
		current = ""
		appendSegment(segment)
	}

	for _, segment := range segments {
		appendSegment(segment)
	}

	if current != "" {
		lines = append(lines, current)
	}

	if len(lines) == 0 {
		lines = []string{help}
	}

	styledLines := make([]string, 0, len(lines))
	for _, line := range lines {
		styledLines = append(styledLines, prefix+helpStyle.Render(line))
	}

	return strings.Join(styledLines, "\n")
}

func (f *formInputs) list() []*textinput.Model {
	return []*textinput.Model{
		&f.model,
		&f.host,
		&f.port,
		&f.ngl,
		&f.parallel,
		&f.batchSize,
		&f.ubatchSize,
		&f.threads,
		&f.threadsBatch,
		&f.cacheTypeK,
		&f.cacheTypeV,
		&f.stopSequence,
		&f.temperature,
		&f.topK,
		&f.topP,
		&f.repeatPenalty,
	}
}

func (m *model) currentCtxSize() int {
	if m.ctxIndex < 0 || m.ctxIndex >= len(ctxSizes) {
		return 0
	}
	return ctxSizes[m.ctxIndex]
}

func cacheTypeOptionIndex(value string) int {
	normalized := normalizeCacheTypeSelection(value)
	for i, option := range cacheTypeOptions {
		if option == normalized {
			return i
		}
	}
	return 0
}

func cycleCacheType(value string, step int) string {
	idx := cacheTypeOptionIndex(value)
	idx = (idx + step + len(cacheTypeOptions)) % len(cacheTypeOptions)
	return cacheTypeOptions[idx]
}

func renderCacheTypeSelector(value string) string {
	current := normalizeCacheTypeSelection(value)
	parts := make([]string, 0, len(cacheTypeOptions))
	for _, option := range cacheTypeOptions {
		if option == current {
			parts = append(parts, lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("39")).Render("["+option+"]"))
		} else {
			parts = append(parts, lipgloss.NewStyle().Foreground(lipgloss.Color("241")).Render(" "+option+" "))
		}
	}
	return strings.Join(parts, " ")
}

func normalizeLaunchMode(value string) string {
	switch strings.TrimSpace(strings.ToLower(value)) {
	case launchModeMinimal:
		return launchModeMinimal
	default:
		return launchModeStandard
	}
}

func launchModeLabel(value string) string {
	if normalizeLaunchMode(value) == launchModeMinimal {
		return "最少参数"
	}
	return "标准"
}

func toggleLaunchMode(value string) string {
	if normalizeLaunchMode(value) == launchModeMinimal {
		return launchModeStandard
	}
	return launchModeMinimal
}

func overflowModeLabel(mode string) string {
	if mode == "reject" {
		return "拒绝"
	}
	return "滑窗"
}

func (m *model) activeInstanceCount() int {
	count := 0
	for _, inst := range m.instances {
		if inst.cmd != nil {
			count++
		}
	}
	return count
}

func (m *model) hasRunningInstances() bool {
	return m.activeInstanceCount() > 0
}

func (m *model) overallHealthStatus() string {
	if len(m.instances) == 0 {
		return "未检查"
	}
	if selected := m.selectedManagedInstance(); selected != nil && selected.HealthStatus != "" {
		return fmt.Sprintf("实例#%d %s", selected.ID, selected.HealthStatus)
	}
	for i := len(m.instances) - 1; i >= 0; i-- {
		if m.instances[i].HealthStatus != "" {
			return fmt.Sprintf("实例#%d %s", m.instances[i].ID, m.instances[i].HealthStatus)
		}
	}
	return "未检查"
}

func (m *model) selectedManagedInstance() *managedInstance {
	if len(m.instances) == 0 {
		return nil
	}
	if m.selectedInstance < 0 {
		m.selectedInstance = 0
	}
	if m.selectedInstance >= len(m.instances) {
		m.selectedInstance = len(m.instances) - 1
	}
	return &m.instances[m.selectedInstance]
}

func (m *model) selectedRunningInstance() *managedInstance {
	if inst := m.selectedManagedInstance(); inst != nil && inst.cmd != nil {
		return inst
	}
	return nil
}

func (m *model) currentAutotuneBaseSpec() LaunchSpec {
	return m.resolvedLaunchSpec()
}

func (m *model) currentAutotuneProfile() autotuneProfile {
	return autotuneProfileForBenchmarkPreset(m.currentBenchmarkPreset())
}

func (m *model) startAutotuneForSelectedModel() tea.Cmd {
	base := m.currentAutotuneBaseSpec()
	if err := validateRequiredFile(base.ModelPath); err != nil {
		m.err = err.Error()
		return nil
	}
	profile := m.currentAutotuneProfile()
	candidates := generateAutotuneCandidates(profile, base)
	if len(candidates) == 0 {
		m.err = "没有可执行的自动调优候选"
		return nil
	}
	for i, preset := range benchmarkPresets {
		if preset.Key == profile.BenchmarkPresetKey {
			m.benchmarkPresetIndex = i
			break
		}
	}
	m.autotuneActive = true
	m.autotuneSession = &autotuneSession{
		ProfileKey:     profile.Key,
		ProfileName:    profile.Name,
		ModelPath:      base.ModelPath,
		Status:         "running",
		CandidateIndex: 0,
		Candidates:     candidates,
	}
	m.err = ""
	m.logLines = append(m.logLines, "", fmt.Sprintf("自动调优开始：%s，共 %d 组候选", profile.Name, len(candidates)))
	m.viewport.SetContent(strings.Join(m.logLines, "\n"))
	m.viewport.GotoBottom()
	return m.startNextAutotuneCandidate()
}

func (m *model) applyBestAutotuneCandidate() {
	if m.autotuneSession == nil {
		m.err = "当前没有自动调优结果可应用"
		return
	}
	best, ok := bestAutotuneResult(m.autotuneSession.Results)
	if !ok || !best.LaunchSucceeded || !best.HealthSucceeded || !best.BenchmarkSucceeded {
		m.err = "当前没有可应用的自动调优推荐"
		return
	}
	for i, size := range ctxSizes {
		if size == best.Candidate.CtxSize {
			m.ctxIndex = i
			break
		}
	}
	m.inputs.cacheTypeK.SetValue(best.Candidate.CacheTypeK)
	m.inputs.cacheTypeV.SetValue(best.Candidate.CacheTypeV)
	m.err = ""
	m.logLines = append(m.logLines, "", "已应用最佳参数：", describeAutotuneRecommendation(best))
	m.viewport.SetContent(strings.Join(m.logLines, "\n"))
	m.viewport.GotoBottom()
}

func (m *model) stopAutotuneInstance(instanceID int) {
	if m.autotuneSession != nil && m.autotuneSession.ActiveInstanceID == instanceID {
		m.autotuneSession.ActiveInstanceID = 0
	}
	m.stopInstance(instanceID)
}

func (m *model) recordAutotuneResult(instanceID int, benchmark benchmarkMeasurement, benchmarkErr error) {
	if !m.autotuneActive || m.autotuneSession == nil {
		return
	}
	if m.autotuneSession.CandidateIndex >= len(m.autotuneSession.Candidates) {
		return
	}
	candidate := m.autotuneSession.Candidates[m.autotuneSession.CandidateIndex]
	result := autotuneRunResult{
		Candidate:          candidate,
		LaunchSucceeded:    true,
		HealthSucceeded:    true,
		BenchmarkSucceeded: benchmarkErr == nil,
		Benchmark:          benchmark,
	}
	if inst := m.managedInstanceByID(instanceID); inst != nil {
		result.Validation = inst.Validation
	}
	if benchmarkErr != nil {
		result.FailureReason = benchmarkErr.Error()
	}
	result.Score = scoreAutotuneResult(result)
	m.autotuneSession.Results = append(m.autotuneSession.Results, result)
}

func (m *model) appendAutotuneSummary() {
	if m.autotuneSession == nil {
		return
	}
	ranked := rankAutotuneResults(m.autotuneSession.Results)
	if len(ranked) > 0 {
		m.autotuneSession.BestCandidateID = ranked[0].Candidate.ID
	}
	m.logLines = append(m.logLines, "", "自动调优完成：")
	for i, result := range ranked {
		m.logLines = append(m.logLines, fmt.Sprintf("%d. %s", i+1, summarizeAutotuneResult(result)))
	}
	if best, ok := bestAutotuneResult(m.autotuneSession.Results); ok {
		recommendation := recommendationFromRunResult(m.autotuneSession.ModelPath, m.autotuneSession.ProfileKey, best, time.Now())
		recommendation.ProfileName = m.autotuneSession.ProfileName
		m.persistAutotuneRecommendation(recommendation)
		m.logLines = append(m.logLines, "", describeAutotuneRecommendation(best), "提示：按 ctrl+a 可应用最佳参数")
	}
	m.viewport.SetContent(strings.Join(m.logLines, "\n"))
	m.viewport.GotoBottom()
}

func (m *model) startNextAutotuneCandidate() tea.Cmd {
	if !m.autotuneActive || m.autotuneSession == nil {
		return nil
	}
	base := m.currentAutotuneBaseSpec()
	for m.autotuneSession.CandidateIndex < len(m.autotuneSession.Candidates) {
		candidate := m.autotuneSession.Candidates[m.autotuneSession.CandidateIndex]
		spec := applyAutotuneCandidate(base, candidate)
		m.logLines = append(m.logLines, "", fmt.Sprintf("自动调优 %d/%d：ctx=%d cache-k=%s cache-v=%s", m.autotuneSession.CandidateIndex+1, len(m.autotuneSession.Candidates), candidate.CtxSize, candidate.CacheTypeK, candidate.CacheTypeV))
		m.viewport.SetContent(strings.Join(m.logLines, "\n"))
		m.viewport.GotoBottom()
		activeInstanceID := m.nextInstanceID
		cmd := m.launchSpec(spec)
		if cmd != nil {
			m.autotuneSession.ActiveInstanceID = activeInstanceID
			return cmd
		}
		result := autotuneRunResult{
			Candidate:       candidate,
			FailureReason:   m.err,
			LaunchSucceeded: false,
		}
		result.Score = scoreAutotuneResult(result)
		m.autotuneSession.Results = append(m.autotuneSession.Results, result)
		m.autotuneSession.CandidateIndex++
	}
	m.autotuneSession.Status = "completed"
	m.appendAutotuneSummary()
	m.autotuneActive = false
	return nil
}

func (m *model) currentBenchmarkPreset() benchmarkPreset {
	return benchmarkPresetAt(m.benchmarkPresetIndex)
}

func formatBenchmarkTimestamp(ts time.Time) string {
	if ts.IsZero() {
		return "未知"
	}
	return ts.Format("2006-01-02 15:04:05")
}

func (m *model) selectedBenchmarkDetailsView() string {
	inst := m.selectedManagedInstance()
	if inst == nil {
		return ""
	}
	result, ok := m.benchmarkResults[inst.ID]
	if !ok {
		if strings.TrimSpace(inst.Benchmark) == "" {
			return ""
		}
		return hintStyle.Render("暂无结构化测速结果")
	}

	lines := []string{
		favStyle.Render("测速详情"),
		hintStyle.Render(fmt.Sprintf("实例#%d %s", inst.ID, inst.DisplayName)),
		hintStyle.Render("模板: " + fallbackBenchmarkValue(result.TemplateName)),
		hintStyle.Render("开始: " + formatBenchmarkTimestamp(result.StartedAt)),
		hintStyle.Render("结束: " + formatBenchmarkTimestamp(result.FinishedAt)),
		hintStyle.Render(fmt.Sprintf("冷启动: %.2fs | PP: %.2fs | TG: %.2fs | 总耗时: %.2fs", result.ColdStart.Seconds(), result.PPDuration.Seconds(), result.TGDuration.Seconds(), result.Total.Seconds())),
		hintStyle.Render(fmt.Sprintf("生成 token: %d | TPS: %.1f tok/s", result.CompletionTokens, result.TokensPerSecond)),
		hintStyle.Render("参数: " + result.Config.summary()),
	}

	return strings.Join(lines, "\n")
}

func (m *model) instanceDisplayName(path string) string {
	for _, dm := range m.localModels {
		if dm.path == path {
			return dm.display
		}
	}
	return filepath.Base(path)
}

func (inst managedInstance) apiModelID() string {
	if strings.TrimSpace(inst.BackendModelID) != "" {
		return strings.TrimSpace(inst.BackendModelID)
	}
	if strings.TrimSpace(inst.Spec.BackendModelID) != "" {
		return strings.TrimSpace(inst.Spec.BackendModelID)
	}
	return strings.TrimSpace(inst.ModelPath)
}

func (m *model) selectedAPIModelID() string {
	if inst := m.selectedManagedInstance(); inst != nil {
		return inst.apiModelID()
	}
	return strings.TrimSpace(m.inputs.model.Value())
}

func primaryModelID(modelIDs []string) string {
	if len(modelIDs) == 0 {
		return ""
	}
	return strings.TrimSpace(modelIDs[0])
}

func (m *model) instanceLogPrefix(inst managedInstance) string {
	return fmt.Sprintf("[实例#%d %s:%s]", inst.ID, inst.DisplayName, inst.Port)
}

func (m *model) updateInstance(instanceID int, apply func(*managedInstance)) {
	for i := range m.instances {
		if m.instances[i].ID == instanceID {
			apply(&m.instances[i])
			return
		}
	}
}

func (m *model) writeInstanceLog(instanceID int, line string) {
	if logger, ok := m.instanceLoggers[instanceID]; ok {
		logger.WriteLine(line)
	}
}

func (m *model) closeInstanceLog(instanceID int) {
	if logger, ok := m.instanceLoggers[instanceID]; ok {
		_ = logger.Close()
		delete(m.instanceLoggers, instanceID)
	}
}

func (m *model) closeAllInstanceLogs() {
	for instanceID := range m.instanceLoggers {
		m.closeInstanceLog(instanceID)
	}
}

func (m *model) launchSpec(spec LaunchSpec) tea.Cmd {
	if err := validateRequiredFile(spec.ModelPath); err != nil {
		m.err = err.Error()
		return nil
	}
	allocatedPort, changed, err := m.autoAssignPortFor(spec.Host, strings.TrimSpace(spec.Port))
	if err != nil {
		m.err = err.Error()
		return nil
	}
	spec.Port = allocatedPort

	bin := "llama-server"
	args := spec.commandArgs()
	m.err = ""
	if changed {
		m.logLines = append(m.logLines, fmt.Sprintf("自动分配空闲端口：%s", allocatedPort))
	}

	instance := managedInstance{
		ID:           m.nextInstanceID,
		ModelPath:    spec.ModelPath,
		DisplayName:  m.instanceDisplayName(spec.ModelPath),
		Spec:         spec,
		Host:         spec.Host,
		Port:         spec.Port,
		Status:       "启动中",
		HealthStatus: "检查中",
		StartedAt:    time.Now(),
	}
	m.nextInstanceID++

	cmd := exec.Command(bin, args...)
	instance.cmd = cmd
	logger, err := newInstanceLogger(instance)
	if err != nil {
		m.err = fmt.Sprintf("创建日志文件失败：%s", err)
		return nil
	}
	instance.LogPath = logger.path
	m.instanceLoggers[instance.ID] = logger

	m.saveCurrentState()
	m.addFavorite()

	stdout, _ := cmd.StdoutPipe()
	stderr, _ := cmd.StderrPipe()

	if err := cmd.Start(); err != nil {
		m.closeInstanceLog(instance.ID)
		m.err = fmt.Sprintf("启动失败：%s", err)
		return nil
	}
	instance.PID = cmd.Process.Pid
	instance.Status = "运行中"
	m.instances = append(m.instances, instance)
	m.selectedInstance = len(m.instances) - 1

	cmdLine := formatCommandForLog(bin, args)
	prefix := m.instanceLogPrefix(instance)
	m.logLines = append(m.logLines, prefix+" "+cmdLine, prefix+" 正在执行启动健康检查...")
	m.writeInstanceLog(instance.ID, prefix+" "+cmdLine)
	m.writeInstanceLog(instance.ID, prefix+" 正在执行启动健康检查...")
	m.writeInstanceLog(instance.ID, "日志文件："+instance.LogPath)

	p := m.program
	go func() {
		scanner := bufio.NewScanner(stdout)
		scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
		for scanner.Scan() {
			m.writeInstanceLog(instance.ID, prefix+" "+scanner.Text())
			if p != nil {
				p.Send(logLineMsg(prefix + " " + scanner.Text()))
			}
		}
	}()
	go func() {
		scanner := bufio.NewScanner(stderr)
		scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
		for scanner.Scan() {
			m.writeInstanceLog(instance.ID, prefix+" "+scanner.Text())
			if p != nil {
				p.Send(logLineMsg(prefix + " " + scanner.Text()))
			}
		}
	}()
	go func() {
		err := cmd.Wait()
		if p != nil {
			p.Send(processExitMsg{instanceID: instance.ID, err: err})
		}
	}()

	return runStartupHealthCheck(instance.ID, instance.Host, instance.Port)
}

func (m *model) runningInstanceIDs() []int {
	ids := make([]int, 0, len(m.instances))
	for _, inst := range m.instances {
		if inst.cmd != nil {
			ids = append(ids, inst.ID)
		}
	}
	return ids
}

func (m *model) managedInstanceByID(instanceID int) *managedInstance {
	for i := range m.instances {
		if m.instances[i].ID == instanceID {
			return &m.instances[i]
		}
	}
	return nil
}

func (m *model) startBenchmarkFor(instanceID int) tea.Cmd {
	inst := m.managedInstanceByID(instanceID)
	if inst == nil || inst.cmd == nil {
		return nil
	}
	preset := m.currentBenchmarkPreset()
	m.benchmarkActive = true
	m.updateInstance(instanceID, func(item *managedInstance) {
		item.Benchmark = "测速中（" + preset.Name + "）"
	})
	line := fmt.Sprintf("实例#%d 开始测速（模板：%s）", instanceID, preset.Name)
	m.logLines = append(m.logLines, "", line)
	m.writeInstanceLog(instanceID, line)
	m.viewport.SetContent(strings.Join(m.logLines, "\n"))
	m.viewport.GotoBottom()
	return runBenchmarkCmd(*inst, preset)
}

func (m *model) appendBenchmarkSummary() {
	if len(m.benchmarkResults) == 0 {
		return
	}
	type row struct {
		id     int
		name   string
		result benchmarkMeasurement
	}
	rows := make([]row, 0, len(m.benchmarkResults))
	for _, inst := range m.instances {
		if result, ok := m.benchmarkResults[inst.ID]; ok {
			rows = append(rows, row{id: inst.ID, name: inst.DisplayName, result: result})
		}
	}
	sort.Slice(rows, func(i, j int) bool {
		return rows[i].result.TokensPerSecond > rows[j].result.TokensPerSecond
	})
	m.logLines = append(m.logLines, "", "批量测速汇总排行：")
	for idx, row := range rows {
		line := fmt.Sprintf("%d. 实例#%d %s | 模板 %s | 冷启动 %.2fs | PP %.2fs | TG %.2fs | TPS %.1f tok/s", idx+1, row.id, row.name, fallbackBenchmarkValue(row.result.TemplateName), row.result.ColdStart.Seconds(), row.result.PPDuration.Seconds(), row.result.TGDuration.Seconds(), row.result.TokensPerSecond)
		m.logLines = append(m.logLines, line)
		m.writeInstanceLog(row.id, line)
		if summary := row.result.Config.summary(); summary != "" {
			configLine := fmt.Sprintf("   参数：%s", summary)
			m.logLines = append(m.logLines, configLine)
			m.writeInstanceLog(row.id, configLine)
		}
	}
	m.viewport.SetContent(strings.Join(m.logLines, "\n"))
	m.viewport.GotoBottom()
}

func (m *model) autoAssignPortFor(host, requested string) (string, bool, error) {
	if err := validateIntField("端口", requested, 1); err != nil {
		return "", false, err
	}
	port, _ := strconv.Atoi(requested)
	if port > 65535 {
		return "", false, fmt.Errorf("端口不能大于 65535")
	}

	used := make(map[int]bool)
	for _, inst := range m.instances {
		if inst.cmd == nil {
			continue
		}
		if p, err := strconv.Atoi(inst.Port); err == nil {
			used[p] = true
		}
	}

	for candidate := port; candidate <= 65535; candidate++ {
		if used[candidate] {
			continue
		}
		available, err := isPortAvailable(host, candidate)
		if err != nil {
			return "", false, err
		}
		if available {
			allocated := strconv.Itoa(candidate)
			return allocated, allocated != requested, nil
		}
	}
	return "", false, fmt.Errorf("未找到可用端口")
}

func (m *model) autoAssignPort() (string, bool, error) {
	return m.autoAssignPortFor(m.inputs.host.Value(), strings.TrimSpace(m.inputs.port.Value()))
}

func isPortAvailable(host string, port int) (bool, error) {
	listenHost := strings.TrimSpace(host)
	switch listenHost {
	case "", "0.0.0.0", "::", "[::]":
		listenHost = "127.0.0.1"
	}
	addr := net.JoinHostPort(listenHost, strconv.Itoa(port))
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return false, nil
	}
	if err := ln.Close(); err != nil {
		return false, err
	}
	return true, nil
}

func (m *model) predictedRiskWarnings() []string {
	if m.metadata.FileSizeBytes <= 0 {
		return nil
	}

	ctx := m.currentCtxSize()
	if ctx == 0 {
		return nil
	}

	ngl, err := strconv.Atoi(strings.TrimSpace(m.resolvedNGL()))
	if err != nil {
		ngl = 0
	}

	sizeGB := float64(m.metadata.FileSizeBytes) / float64(1<<30)
	quant := strings.ToUpper(m.metadata.QuantLabel)
	_, kvGiB, totalGiB, budgetGiB := m.estimatedMemoryGiB()
	warnings := make([]string, 0, 5)

	if budgetGiB > 0 && totalGiB > budgetGiB {
		warnings = append(warnings, fmt.Sprintf("预估高风险：预计占用 %.1f GB，超过当前保守预算 %.1f GB", totalGiB, budgetGiB))
	} else if budgetGiB > 0 && totalGiB > budgetGiB*0.85 {
		warnings = append(warnings, fmt.Sprintf("预估注意：预计占用 %.1f GB，已接近当前保守预算 %.1f GB，建议关注启动日志中的内存 fit 结果", totalGiB, budgetGiB))
	}

	if ctx >= 262144 && sizeGB >= 12 {
		warnings = append(warnings, fmt.Sprintf("预估高风险：当前 %dk ctx + %.1f GB 模型，KV cache 和内存压力很高", ctx/1024, sizeGB))
	} else if ctx >= 131072 && sizeGB >= 10 {
		warnings = append(warnings, fmt.Sprintf("预估注意：当前 %dk ctx + %.1f GB 模型会显著增加内存占用", ctx/1024, sizeGB))
	} else if ctx >= 65536 && sizeGB >= 20 {
		warnings = append(warnings, fmt.Sprintf("预估注意：%.1f GB 大模型配合 %dk ctx，占用较高，建议关注启动后的 fit 与 KV 日志", sizeGB, ctx/1024))
	}

	if ngl >= 90 && sizeGB >= 18 {
		warnings = append(warnings, fmt.Sprintf("预估高风险：GPU层=%d 接近全上卡，%.1f GB 模型在小内存机器上可能压力过高", ngl, sizeGB))
	} else if ngl >= 60 && sizeGB >= 24 {
		warnings = append(warnings, fmt.Sprintf("预估注意：GPU层=%d 对 %.1f GB 模型偏高，建议关注是否全部成功上 GPU", ngl, sizeGB))
	}

	if (strings.Contains(quant, "Q8") || strings.Contains(quant, "F16") || strings.Contains(quant, "BF16")) && sizeGB >= 20 {
		warnings = append(warnings, fmt.Sprintf("预估注意：当前量化 %s 较重，建议在高 ctx 场景下预留更多内存", quant))
	}
	if kvGiB > 0 && kvGiB >= sizeGB*0.5 {
		warnings = append(warnings, fmt.Sprintf("预估注意：预计 KV cache 占用 %.1f GB，已接近模型权重体积的一半", kvGiB))
	}

	return warnings
}

func hasStrongRuntimeSuccess(v runtimeValidation) bool {
	return v.MetalEnabled && v.FitSucceeded && v.GPULayersTotal > 0 && v.GPULayersOffloaded == v.GPULayersTotal && !v.PartialOffload && !v.CPUFallbackDetected && !v.StartupFailed
}

func validatedRuntimeMessages(inst managedInstance) []string {
	v := inst.Validation
	messages := make([]string, 0, 10)
	if v.MetalEnabled {
		device := v.MetalDeviceName
		if strings.TrimSpace(device) == "" {
			device = "Metal"
		}
		messages = append(messages, fmt.Sprintf("已验证：Metal 路径正常（%s）", device))
	}
	if v.FitSucceeded {
		messages = append(messages, "已验证：参数成功 fit 到设备内存")
	}
	if v.ProjectedMiB > 0 && v.FreeMiB > 0 {
		messages = append(messages, fmt.Sprintf("已验证：预计使用 %d MiB，可用 %d MiB", v.ProjectedMiB, v.FreeMiB))
	}
	if v.RemainingMiB > 0 {
		messages = append(messages, fmt.Sprintf("已验证：剩余约 %d MiB，余量充足", v.RemainingMiB))
	}
	if v.GPULayersTotal > 0 {
		if v.GPULayersOffloaded == v.GPULayersTotal {
			messages = append(messages, fmt.Sprintf("已验证：%d/%d 层成功上 GPU", v.GPULayersOffloaded, v.GPULayersTotal))
		} else if v.GPULayersOffloaded > 0 {
			messages = append(messages, fmt.Sprintf("警告：仅 %d/%d 层上 GPU，已发生部分回退", v.GPULayersOffloaded, v.GPULayersTotal))
		}
	}
	for _, note := range v.ValidationNotes {
		messages = append(messages, "信息："+note)
	}
	for _, warning := range v.ValidationWarnings {
		messages = append(messages, "警告："+warning)
	}
	for _, err := range v.ValidationErrors {
		messages = append(messages, "错误："+err)
	}
	return messages
}

func (m *model) effectiveRiskWarnings() []string {
	inst := m.selectedManagedInstance()
	if inst == nil {
		return m.predictedRiskWarnings()
	}
	validated := validatedRuntimeMessages(*inst)
	if hasStrongRuntimeSuccess(inst.Validation) {
		return validated
	}
	return append(m.predictedRiskWarnings(), validated...)
}

func initialModel() *model {
	cfg := loadConfig()

	mkInput := func(placeholder, value string) textinput.Model {
		ti := textinput.New()
		ti.Placeholder = placeholder
		ti.SetValue(value)
		ti.CharLimit = 256
		return ti
	}

	m := &model{
		inputs: formInputs{
			model:         mkInput("模型路径（上下键浏览本地模型）", cfg.Model),
			host:          mkInput("0.0.0.0", cfg.Host),
			port:          mkInput("11434", cfg.Port),
			ngl:           mkInput("auto", cfg.NGL),
			parallel:      mkInput("auto", cfg.Parallel),
			batchSize:     mkInput("auto", cfg.BatchSize),
			ubatchSize:    mkInput("auto", cfg.UBatchSize),
			threads:       mkInput("auto", cfg.Threads),
			threadsBatch:  mkInput("auto", cfg.ThreadsBatch),
			cacheTypeK:    mkInput("f16", normalizeCacheTypeSelection(cfg.CacheTypeK)),
			cacheTypeV:    mkInput("f16", normalizeCacheTypeSelection(cfg.CacheTypeV)),
			stopSequence:  mkInput("例如 <end_of_turn>", cfg.StopSequence),
			temperature:   mkInput("留空使用默认值", cfg.Temp),
			topK:          mkInput("留空使用默认值", cfg.TopK),
			topP:          mkInput("留空使用默认值", cfg.TopP),
			repeatPenalty: mkInput("留空使用默认值", cfg.RepeatPenalty),
		},
		ctxIndex:             cfg.CtxIndex,
		launchMode:           cfg.LaunchMode,
		overflowMode:         cfg.OverflowMode,
		swaFull:              cfg.SWAFull,
		flashAttn:            cfg.FlashAttn,
		cfg:                  cfg,
		focus:                fieldModel,
		favorites:            cfg.Favorites,
		activeModelPath:      cfg.Model,
		modelIndex:           -1,
		nextInstanceID:       1,
		instanceLoggers:      map[int]*instanceLogger{},
		benchmarkResults:     map[int]benchmarkMeasurement{},
		benchmarkPresetIndex: 0,
		systemMemoryBytes:    detectSystemMemoryBytes(),
	}
	m.playgroundInput = mkInput("输入一条提示词后按 Enter 发送", "")
	m.playgroundInput.Width = 80
	if _, ok := cfg.Profiles[cfg.Model]; ok && cfg.Model != "" {
		m.profileLoaded = true
	}
	m.inputs.model.Width = 60
	m.inputs.host.Width = 20
	m.inputs.port.Width = 10
	m.inputs.ngl.Width = 10
	m.inputs.parallel.Width = 10
	m.inputs.batchSize.Width = 10
	m.inputs.ubatchSize.Width = 10
	m.inputs.threads.Width = 10
	m.inputs.threadsBatch.Width = 10
	m.inputs.cacheTypeK.Width = 10
	m.inputs.cacheTypeV.Width = 10
	m.inputs.stopSequence.Width = 10
	m.inputs.temperature.Width = 10
	m.inputs.topK.Width = 10
	m.inputs.topP.Width = 10
	m.inputs.repeatPenalty.Width = 10
	m.inputs.model.Focus()
	return m
}

func (m *model) Init() tea.Cmd {
	return tea.Batch(textinput.Blink, tea.WindowSize(), m.scanModelsCmd(), m.queueMetadataLoad())
}

func (m *model) scanModelsCmd() tea.Cmd {
	m.modelsLoading = true
	return func() tea.Msg {
		return modelsScannedMsg{models: discoverModels()}
	}
}

func (m *model) queueMetadataLoad() tea.Cmd {
	path := strings.TrimSpace(m.inputs.model.Value())
	if path == "" || !strings.HasSuffix(strings.ToLower(path), ".gguf") {
		m.metadata = modelMetadata{}
		m.metadataPath = ""
		m.currentMMProjPath = ""
		m.metadataErr = ""
		m.metadataLoading = false
		m.inputs.cacheTypeK.SetValue("f16")
		m.inputs.cacheTypeV.SetValue("f16")
		m.inputs.stopSequence.SetValue("")
		m.inputs.temperature.SetValue("")
		m.inputs.topK.SetValue("")
		m.inputs.topP.SetValue("")
		m.inputs.repeatPenalty.SetValue("")
		return nil
	}
	if info, err := os.Stat(path); err != nil || info.IsDir() {
		m.metadata = modelMetadata{}
		m.metadataPath = ""
		m.currentMMProjPath = ""
		m.metadataErr = ""
		m.metadataLoading = false
		m.inputs.cacheTypeK.SetValue("f16")
		m.inputs.cacheTypeV.SetValue("f16")
		m.inputs.stopSequence.SetValue("")
		m.inputs.temperature.SetValue("")
		m.inputs.topK.SetValue("")
		m.inputs.topP.SetValue("")
		m.inputs.repeatPenalty.SetValue("")
		return nil
	}
	mmprojPath := inferMMProjForPath(path, m.localModels)
	if path == m.metadataPath {
		m.currentMMProjPath = mmprojPath
		return nil
	}
	if m.activeModelPath != "" && m.activeModelPath != path {
		m.persistProfileFor(m.activeModelPath)
	}
	if profile, ok := m.cfg.Profiles[path]; ok {
		m.applyProfile(profile)
	} else {
		m.profileLoaded = false
	}
	m.activeModelPath = path
	m.currentMMProjPath = mmprojPath
	m.metadata = modelMetadata{}
	m.metadataPath = path
	m.metadataErr = ""
	m.metadataLoading = true
	return func() tea.Msg {
		meta, err := loadModelMetadata(path)
		return modelMetadataMsg{path: path, meta: meta, err: err}
	}
}

func (m *model) applyMetadata(meta modelMetadata) {
	m.metadata = meta
	m.metadataErr = ""
	if meta.ContextLength > 0 && !m.profileLoaded {
		bestIdx := -1
		for i, size := range ctxSizes {
			if size == meta.ContextLength {
				bestIdx = i
				break
			}
			if size < meta.ContextLength {
				bestIdx = i
			}
		}
		if bestIdx >= 0 {
			m.ctxIndex = bestIdx
		}
	}
}

func (m *model) currentProfile() modelProfile {
	return modelProfile{
		LaunchMode:    m.launchMode,
		Host:          m.inputs.host.Value(),
		Port:          m.inputs.port.Value(),
		NGL:           m.inputs.ngl.Value(),
		Parallel:      m.inputs.parallel.Value(),
		BatchSize:     m.inputs.batchSize.Value(),
		UBatchSize:    m.inputs.ubatchSize.Value(),
		Threads:       m.inputs.threads.Value(),
		ThreadsBatch:  m.inputs.threadsBatch.Value(),
		CacheTypeK:    m.inputs.cacheTypeK.Value(),
		CacheTypeV:    m.inputs.cacheTypeV.Value(),
		StopSequence:  m.inputs.stopSequence.Value(),
		Temp:          m.inputs.temperature.Value(),
		TopK:          m.inputs.topK.Value(),
		TopP:          m.inputs.topP.Value(),
		RepeatPenalty: m.inputs.repeatPenalty.Value(),
		CtxIndex:      m.ctxIndex,
		OverflowMode:  m.overflowMode,
		SWAFull:       m.swaFull,
		FlashAttn:     m.flashAttn,
	}
}

func (m *model) applyProfile(profile modelProfile) {
	m.launchMode = normalizeLaunchMode(profile.LaunchMode)
	m.inputs.host.SetValue(profile.Host)
	m.inputs.port.SetValue(profile.Port)
	m.inputs.ngl.SetValue(profile.NGL)
	m.inputs.parallel.SetValue(profile.Parallel)
	m.inputs.batchSize.SetValue(profile.BatchSize)
	m.inputs.ubatchSize.SetValue(profile.UBatchSize)
	m.inputs.threads.SetValue(profile.Threads)
	m.inputs.threadsBatch.SetValue(profile.ThreadsBatch)
	m.inputs.cacheTypeK.SetValue(normalizeCacheTypeSelection(profile.CacheTypeK))
	m.inputs.cacheTypeV.SetValue(normalizeCacheTypeSelection(profile.CacheTypeV))
	m.inputs.stopSequence.SetValue(profile.StopSequence)
	m.inputs.temperature.SetValue(profile.Temp)
	m.inputs.topK.SetValue(profile.TopK)
	m.inputs.topP.SetValue(profile.TopP)
	m.inputs.repeatPenalty.SetValue(profile.RepeatPenalty)
	m.ctxIndex = profile.CtxIndex
	m.overflowMode = profile.OverflowMode
	m.swaFull = profile.SWAFull
	m.flashAttn = profile.FlashAttn
	m.profileLoaded = true
}

func (m *model) persistProfileFor(path string) {
	path = strings.TrimSpace(path)
	if path == "" {
		return
	}
	if m.cfg.Profiles == nil {
		m.cfg.Profiles = map[string]modelProfile{}
	}
	m.cfg.Profiles[path] = m.currentProfile()
	m.cfg.Favorites = m.favorites
}

func (m *model) saveCurrentState() {
	currentModel := strings.TrimSpace(m.inputs.model.Value())
	if currentModel != "" {
		m.persistProfileFor(currentModel)
	}
	m.cfg.Model = currentModel
	m.cfg.Favorites = m.favorites
	applyProfileToConfig(&m.cfg, m.currentProfile())
	saveConfig(m.cfg)
}

// syncModelIndex sets modelIndex to match current input value, or -1 if no match.
func (m *model) syncModelIndex() {
	val := m.inputs.model.Value()
	for i, dm := range m.localModels {
		if dm.path == val {
			m.modelIndex = i
			return
		}
	}
	m.modelIndex = -1
}

func (m *model) currentConfig() config {
	cfg := m.cfg
	cfg.Model = m.inputs.model.Value()
	cfg.Favorites = m.favorites
	applyProfileToConfig(&cfg, m.currentProfile())
	if cfg.Profiles == nil {
		cfg.Profiles = map[string]modelProfile{}
	}
	if cfg.Model != "" {
		cfg.Profiles[cfg.Model] = m.currentProfile()
	}
	return cfg
}

func (m *model) persistAutotuneRecommendation(recommendation autotuneRecommendation) {
	if recommendation.ModelPath == "" || recommendation.ProfileKey == "" {
		return
	}
	if m.cfg.AutotuneRecommendations == nil {
		m.cfg.AutotuneRecommendations = map[string]autotuneRecommendation{}
	}
	m.cfg.AutotuneRecommendations[autotuneRecommendationKey(recommendation.ModelPath, recommendation.ProfileKey)] = recommendation
	saveConfig(m.currentConfig())
}

func (m *model) currentAutotuneRecommendation() (autotuneRecommendation, bool) {
	modelPath := strings.TrimSpace(m.inputs.model.Value())
	if modelPath == "" {
		return autotuneRecommendation{}, false
	}
	profileKey := m.currentAutotuneProfile().Key
	recommendation, ok := m.cfg.AutotuneRecommendations[autotuneRecommendationKey(modelPath, profileKey)]
	return recommendation, ok
}

func (m *model) currentBenchmarkContext() (benchmarkContext, bool) {
	modelPath := strings.TrimSpace(m.inputs.model.Value())
	if modelPath == "" {
		return benchmarkContext{}, false
	}
	return m.latestBenchmarkContext(modelPath, m.currentBenchmarkPreset().Key)
}

func (m *model) benchmarkContextSummary() string {
	context, ok := m.currentBenchmarkContext()
	if !ok {
		return ""
	}
	return fmt.Sprintf("最近基准：%s | ctx=%d cache-k=%s cache-v=%s | PP %.2fs / TG %.2fs / TPS %.1f tok/s", fallbackBenchmarkValue(context.TemplateName), context.Spec.CtxSize, fallbackBenchmarkValue(context.Spec.CacheTypeK), fallbackBenchmarkValue(context.Spec.CacheTypeV), context.Result.PPDuration.Seconds(), context.Result.TGDuration.Seconds(), context.Result.TokensPerSecond)
}

func formatBenchmarkMeasurementSummary(label string, spec LaunchSpec, result benchmarkMeasurement) string {
	return fmt.Sprintf("%s：ctx=%d cache-k=%s cache-v=%s | PP %.2fs / TG %.2fs / TPS %.1f tok/s", label, spec.CtxSize, fallbackBenchmarkValue(spec.CacheTypeK), fallbackBenchmarkValue(spec.CacheTypeV), result.PPDuration.Seconds(), result.TGDuration.Seconds(), result.TokensPerSecond)
}

func (m *model) benchmarkComparisonView() string {
	inst := m.selectedManagedInstance()
	if inst == nil {
		return ""
	}
	currentResult, ok := m.benchmarkResults[inst.ID]
	if !ok {
		return ""
	}
	lines := []string{favStyle.Render("配置 / 结果对照")}
	lines = append(lines, hintStyle.Render(formatBenchmarkMeasurementSummary("当前结果", inst.Spec, currentResult)))
	if context, ok := m.currentBenchmarkContext(); ok {
		lines = append(lines, hintStyle.Render(formatBenchmarkMeasurementSummary("最近结果", context.Spec, context.Result)))
		deltaPP := currentResult.PPDuration.Seconds() - context.Result.PPDuration.Seconds()
		deltaTG := currentResult.TGDuration.Seconds() - context.Result.TGDuration.Seconds()
		deltaTPS := currentResult.TokensPerSecond - context.Result.TokensPerSecond
		lines = append(lines, hintStyle.Render(fmt.Sprintf("差异：ΔPP %+0.2fs | ΔTG %+0.2fs | ΔTPS %+0.1f tok/s", deltaPP, deltaTG, deltaTPS)))
	}
	return strings.Join(lines, "\n")
}

func (m *model) currentAutoValueRecommendation() (autotuneRecommendation, bool) {
	return m.currentAutotuneRecommendation()
}

func (m *model) addFavorite() {
	val := m.inputs.model.Value()
	if val == "" {
		return
	}
	for _, f := range m.favorites {
		if f == val {
			return
		}
	}
	m.favorites = append(m.favorites, val)
	m.saveCurrentState()
}

func (m *model) removeFavorite(idx int) {
	if idx < 0 || idx >= len(m.favorites) {
		return
	}
	m.favorites = append(m.favorites[:idx], m.favorites[idx+1:]...)
	m.saveCurrentState()
}

func (m *model) focusInput() {
	for _, input := range m.inputs.list() {
		input.Blur()
	}
	inputs := m.inputs.list()
	if m.focus >= 0 && m.focus < len(inputs) {
		inputs[m.focus].Focus()
	}
}

func (m *model) buildCommand() (string, []string) {
	spec := m.resolvedLaunchSpec()
	return "llama-server", spec.commandArgs()
}

func formatCommandForLog(bin string, args []string) string {
	displayArgs := make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		displayArgs = append(displayArgs, args[i])
		if args[i] == "--chat-template" && i+1 < len(args) {
			displayArgs = append(displayArgs, "<template>")
			i++
		}
	}
	return fmt.Sprintf("$ %s %s", bin, strings.Join(displayArgs, " "))
}

func healthCheckBaseURL(host, port string) string {
	host = strings.TrimSpace(host)
	port = strings.TrimSpace(port)
	switch host {
	case "", "0.0.0.0", "::", "[::]":
		host = "127.0.0.1"
	}
	return fmt.Sprintf("http://%s:%s", host, port)
}

func runStartupHealthCheck(instanceID int, host, port string) tea.Cmd {
	baseURL := healthCheckBaseURL(host, port)
	return func() tea.Msg {
		client := &http.Client{Timeout: 2 * time.Second}
		deadline := time.Now().Add(20 * time.Second)
		lastErr := error(nil)

		for time.Now().Before(deadline) {
			if lines, err := tryStartupHealthCheck(client, baseURL); err == nil {
				return healthCheckMsg{
					instanceID: instanceID,
					ready:      true,
					status:     "API 就绪",
					lines:      lines,
					modelIDs:   modelIDsFromHealthLines(lines),
				}
			} else {
				lastErr = err
			}
			time.Sleep(500 * time.Millisecond)
		}

		lines := []string{fmt.Sprintf("健康检查失败：%s", baseURL)}
		if lastErr != nil {
			lines = append(lines, "最后错误: "+lastErr.Error())
		}
		return healthCheckMsg{
			instanceID: instanceID,
			ready:      false,
			status:     "检查失败",
			lines:      lines,
			err:        lastErr,
		}
	}
}

func tryStartupHealthCheck(client *http.Client, baseURL string) ([]string, error) {
	lines := []string{fmt.Sprintf("正在检查 API：%s", baseURL)}

	healthReq, err := http.NewRequest(http.MethodGet, baseURL+"/health", nil)
	if err != nil {
		return nil, err
	}
	healthResp, err := client.Do(healthReq)
	if err == nil {
		defer healthResp.Body.Close()
		if healthResp.StatusCode == http.StatusOK {
			lines = append(lines, "GET /health -> 200 OK")
		} else {
			lines = append(lines, fmt.Sprintf("GET /health -> %d", healthResp.StatusCode))
		}
	}

	modelsReq, err := http.NewRequest(http.MethodGet, baseURL+"/v1/models", nil)
	if err != nil {
		return nil, err
	}
	modelsResp, err := client.Do(modelsReq)
	if err != nil {
		return nil, err
	}
	defer modelsResp.Body.Close()
	if modelsResp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("GET /v1/models 返回 %d", modelsResp.StatusCode)
	}

	var payload struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.NewDecoder(modelsResp.Body).Decode(&payload); err != nil {
		return nil, fmt.Errorf("解析 /v1/models 失败：%w", err)
	}
	modelCount := len(payload.Data)
	modelIDs := make([]string, 0, modelCount)
	for _, item := range payload.Data {
		if item.ID != "" {
			modelIDs = append(modelIDs, item.ID)
		}
	}
	if modelCount > 0 && payload.Data[0].ID != "" {
		lines = append(lines, fmt.Sprintf("GET /v1/models -> 200 OK（%d 个模型，首个: %s）", modelCount, payload.Data[0].ID))
	} else {
		lines = append(lines, fmt.Sprintf("GET /v1/models -> 200 OK（%d 个模型）", modelCount))
	}
	lines = append(lines,
		"API URL: "+baseURL,
		"接口类型: OpenAI-compatible chat/completions/embeddings + health/models",
		"模型ID: "+strings.Join(modelIDs, ", "),
		"API Key: ",
	)

	return lines, nil
}

func modelIDsFromHealthLines(lines []string) []string {
	for _, line := range lines {
		if !strings.HasPrefix(line, "模型ID: ") {
			continue
		}
		raw := strings.TrimSpace(strings.TrimPrefix(line, "模型ID: "))
		if raw == "" {
			return nil
		}
		parts := strings.Split(raw, ",")
		ids := make([]string, 0, len(parts))
		for _, part := range parts {
			id := strings.TrimSpace(part)
			if id != "" {
				ids = append(ids, id)
			}
		}
		return ids
	}
	return nil
}

func shellQuote(value string) string {
	if value == "" {
		return "''"
	}
	return "'" + strings.ReplaceAll(value, "'", "'\"'\"'") + "'"
}

func exportedTemplatePath(modelPath string) string {
	name := strings.TrimSuffix(filepath.Base(modelPath), filepath.Ext(modelPath))
	name = strings.ReplaceAll(name, " ", "-")
	h := fnv.New32a()
	_, _ = h.Write([]byte(modelPath))
	fileName := fmt.Sprintf("%s-%08x.jinja", name, h.Sum32())
	return filepath.Join(configRootPath(), "templates", fileName)
}

func exportChatTemplate(modelPath, chatTemplate string) (string, error) {
	if strings.TrimSpace(chatTemplate) == "" {
		return "", nil
	}
	templatePath := exportedTemplatePath(modelPath)
	if err := os.MkdirAll(filepath.Dir(templatePath), 0o755); err != nil {
		return "", err
	}
	if err := os.WriteFile(templatePath, []byte(chatTemplate), 0o644); err != nil {
		return "", err
	}
	return templatePath, nil
}

func marshalJSONNoEscape(value any) string {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(value); err != nil {
		return "{}"
	}
	return strings.TrimSpace(buf.String())
}

func (m *model) exportStartCommand() (string, string, error) {
	spec := m.resolvedLaunchSpec()
	bin := "llama-server"
	args := spec.commandArgs()
	templatePath := ""
	if spec.ChatTemplate != "" {
		path, err := exportChatTemplate(spec.ModelPath, spec.ChatTemplate)
		if err != nil {
			return "", "", err
		}
		templatePath = path
		rewritten := make([]string, 0, len(args))
		for i := 0; i < len(args); i++ {
			if args[i] == "--chat-template" && i+1 < len(args) {
				rewritten = append(rewritten, "--chat-template-file", templatePath)
				i++
				continue
			}
			rewritten = append(rewritten, args[i])
		}
		args = rewritten
	}
	parts := make([]string, 0, len(args)+1)
	parts = append(parts, bin)
	for _, arg := range args {
		parts = append(parts, shellQuote(arg))
	}
	return strings.Join(parts, " "), templatePath, nil
}

func (m *model) exportCurlCommand() string {
	spec := m.resolvedLaunchSpec()
	baseURL := healthCheckBaseURL(spec.Host, spec.Port)
	body := map[string]any{
		"model": m.selectedAPIModelID(),
		"messages": []map[string]string{{
			"role":    "user",
			"content": "你好，请简单介绍一下你自己。",
		}},
	}
	if spec.Temperature != "" {
		if parsed, err := strconv.ParseFloat(spec.Temperature, 64); err == nil {
			body["temperature"] = parsed
		}
	}
	if spec.TopK != "" {
		if parsed, err := strconv.ParseFloat(spec.TopK, 64); err == nil {
			body["top_k"] = int(parsed)
		}
	}
	if spec.TopP != "" {
		if parsed, err := strconv.ParseFloat(spec.TopP, 64); err == nil {
			body["top_p"] = parsed
		}
	}
	if spec.RepeatPenalty != "" {
		if parsed, err := strconv.ParseFloat(spec.RepeatPenalty, 64); err == nil {
			body["repeat_penalty"] = parsed
		}
	}
	if spec.StopSequence != "" {
		body["stop"] = []string{spec.StopSequence}
	}
	payload := marshalJSONNoEscape(body)
	return fmt.Sprintf("curl %s/v1/chat/completions -H %s -d %s", shellQuote(baseURL), shellQuote("Content-Type: application/json"), shellQuote(payload))
}

func (m *model) exportCommandsToLog() {
	startCommand, templatePath, err := m.exportStartCommand()
	if err != nil {
		m.err = "导出命令失败"
		m.logLines = append(m.logLines, "", "导出失败："+err.Error())
		m.viewport.SetContent(strings.Join(m.logLines, "\n"))
		m.viewport.GotoBottom()
		return
	}
	lines := []string{"", "导出启动命令：", startCommand, "", "导出 curl 示例：", m.exportCurlCommand()}
	if templatePath != "" {
		lines = append(lines, "", "聊天模板文件：", templatePath)
	}
	if jsonPath, csvPath, err := exportBenchmarkResults(m.benchmarkResults, m.instances, time.Now()); err != nil {
		m.err = "导出测速结果失败"
		lines = append(lines, "", "导出测速结果失败：", err.Error())
	} else if jsonPath != "" && csvPath != "" {
		lines = append(lines, "", "导出测速结果(JSON)：", jsonPath, "", "导出测速结果(CSV)：", csvPath)
	}
	m.logLines = append(m.logLines, lines...)
	m.viewport.SetContent(strings.Join(m.logLines, "\n"))
	m.viewport.GotoBottom()
	if m.err == "导出测速结果失败" {
		return
	}
	m.err = ""
}

func (m *model) exportBenchmarkResultsToLog() {
	jsonPath, csvPath, err := exportBenchmarkResults(m.benchmarkResults, m.instances, time.Now())
	if err != nil {
		m.err = "导出测速结果失败"
		m.logLines = append(m.logLines, "", "导出测速结果失败：", err.Error())
		m.viewport.SetContent(strings.Join(m.logLines, "\n"))
		m.viewport.GotoBottom()
		return
	}
	if jsonPath == "" || csvPath == "" {
		m.err = "当前没有可导出的测速结果"
		return
	}
	m.err = ""
	m.logLines = append(m.logLines, "", "导出测速结果(JSON)：", jsonPath, "", "导出测速结果(CSV)：", csvPath)
	m.viewport.SetContent(strings.Join(m.logLines, "\n"))
	m.viewport.GotoBottom()
}

func copyTextToClipboard(text string) error {
	commands := [][]string{}
	switch runtime.GOOS {
	case "darwin":
		commands = append(commands, []string{"pbcopy"})
	case "linux":
		commands = append(commands, []string{"wl-copy"}, []string{"xclip", "-selection", "clipboard"}, []string{"xsel", "--clipboard", "--input"})
	default:
		commands = append(commands, []string{"pbcopy"}, []string{"wl-copy"}, []string{"xclip", "-selection", "clipboard"}, []string{"xsel", "--clipboard", "--input"})
	}

	for _, parts := range commands {
		if len(parts) == 0 {
			continue
		}
		if _, err := exec.LookPath(parts[0]); err != nil {
			continue
		}
		cmd := exec.Command(parts[0], parts[1:]...)
		cmd.Stdin = strings.NewReader(text)
		if err := cmd.Run(); err == nil {
			return nil
		}
	}

	return fmt.Errorf("未找到可用的剪贴板命令")
}

func (m *model) copyLogsToClipboard() {
	text := strings.Join(m.logLines, "\n")
	if strings.TrimSpace(text) == "" {
		m.err = "当前没有可复制的日志"
		return
	}
	if err := copyTextToClipboard(text); err != nil {
		m.err = "复制日志失败"
		m.logLines = append(m.logLines, "", "复制日志失败："+err.Error())
		m.viewport.SetContent(strings.Join(m.logLines, "\n"))
		m.viewport.GotoBottom()
		return
	}
	m.err = ""
	m.logLines = append(m.logLines, "", "日志已复制到剪贴板")
	m.viewport.SetContent(strings.Join(m.logLines, "\n"))
	m.viewport.GotoBottom()
}

func validateRequiredFile(path string) error {
	path = strings.TrimSpace(path)
	if path == "" {
		return fmt.Errorf("模型不能为空")
	}
	info, err := os.Stat(path)
	if err != nil {
		return fmt.Errorf("模型文件不存在")
	}
	if info.IsDir() {
		return fmt.Errorf("模型路径不能是目录")
	}
	if !strings.HasSuffix(strings.ToLower(path), ".gguf") {
		return fmt.Errorf("模型文件必须是 .gguf")
	}
	if isMMProjFile(path) {
		return fmt.Errorf("mmproj 文件不能作为主模型启动")
	}
	return nil
}

func validateIntField(label, value string, min int) error {
	value = strings.TrimSpace(value)
	if value == "" {
		return fmt.Errorf("%s不能为空", label)
	}
	parsed, err := strconv.Atoi(value)
	if err != nil {
		return fmt.Errorf("%s必须是整数", label)
	}
	if parsed < min {
		return fmt.Errorf("%s不能小于 %d", label, min)
	}
	return nil
}

func validateAutoIntField(label, value string, min int) error {
	if normalizedAutoValue(value) {
		return nil
	}
	return validateIntField(label, value, min)
}

func validateFloatField(label, value string, min, max float64, allowEmpty bool) error {
	value = strings.TrimSpace(value)
	if value == "" {
		if allowEmpty {
			return nil
		}
		return fmt.Errorf("%s不能为空", label)
	}
	parsed, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return fmt.Errorf("%s必须是数字", label)
	}
	if parsed < min || parsed > max {
		return fmt.Errorf("%s必须在 %.2f 到 %.2f 之间", label, min, max)
	}
	return nil
}

func (m *model) validateInputs() error {
	if err := validateRequiredFile(m.inputs.model.Value()); err != nil {
		return err
	}
	if strings.TrimSpace(m.inputs.host.Value()) == "" {
		return fmt.Errorf("地址不能为空")
	}
	if err := validateIntField("端口", m.inputs.port.Value(), 1); err != nil {
		return err
	}
	port, _ := strconv.Atoi(strings.TrimSpace(m.inputs.port.Value()))
	if port > 65535 {
		return fmt.Errorf("端口不能大于 65535")
	}
	if err := validateAutoIntField("GPU层", m.inputs.ngl.Value(), 0); err != nil {
		return err
	}
	if err := validateAutoIntField("并发预测", m.inputs.parallel.Value(), 1); err != nil {
		return err
	}
	if err := validateAutoIntField("批处理大小", m.inputs.batchSize.Value(), 1); err != nil {
		return err
	}
	if err := validateAutoIntField("物理批处理大小", m.inputs.ubatchSize.Value(), 1); err != nil {
		return err
	}
	batchSize, err := strconv.Atoi(strings.TrimSpace(m.resolvedBatchSize()))
	if err == nil {
		ubatchSize, err := strconv.Atoi(strings.TrimSpace(m.resolvedUBatchSize()))
		if err == nil && ubatchSize > batchSize {
			return fmt.Errorf("物理批处理大小不能大于批处理大小")
		}
	}
	if err := validateAutoIntField("CPU线程", m.inputs.threads.Value(), 1); err != nil {
		return err
	}
	if err := validateAutoIntField("批处理线程", m.inputs.threadsBatch.Value(), 1); err != nil {
		return err
	}
	if err := validateCacheTypeField("Cache Type K", m.inputs.cacheTypeK.Value()); err != nil {
		return err
	}
	if err := validateCacheTypeField("Cache Type V", m.inputs.cacheTypeV.Value()); err != nil {
		return err
	}
	if err := validateFloatField("温度", m.inputs.temperature.Value(), 0, 10, true); err != nil {
		return err
	}
	if value := strings.TrimSpace(m.inputs.topK.Value()); value != "" {
		if err := validateIntField("Top-K", value, 0); err != nil {
			return err
		}
	}
	if err := validateFloatField("Top-P", m.inputs.topP.Value(), 0, 1, true); err != nil {
		return err
	}
	if err := validateFloatField("重复惩罚", m.inputs.repeatPenalty.Value(), 0, 10, true); err != nil {
		return err
	}
	return nil
}

func (m *model) launch() tea.Cmd {
	bin := "llama-server"
	if _, err := exec.LookPath(bin); err != nil {
		m.err = "未在 PATH 中找到 llama-server"
		return nil
	}

	if err := m.validateInputs(); err != nil {
		m.err = err.Error()
		return nil
	}
	return m.launchSpec(m.resolvedLaunchSpec())
}

func (m *model) stopInstance(instanceID int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for i := range m.instances {
		if m.instances[i].ID == instanceID && m.instances[i].cmd != nil && m.instances[i].cmd.Process != nil {
			_ = m.instances[i].cmd.Process.Signal(syscall.SIGINT)
			return
		}
	}
}

func (m *model) stopAllInstances() {
	for _, inst := range m.instances {
		if inst.cmd != nil {
			m.stopInstance(inst.ID)
		}
	}
}

func (m *model) moveSelectedInstance(delta int) {
	if len(m.instances) == 0 || delta == 0 {
		return
	}
	m.selectedInstance += delta
	if m.selectedInstance < 0 {
		m.selectedInstance = 0
	}
	if m.selectedInstance >= len(m.instances) {
		m.selectedInstance = len(m.instances) - 1
	}
}

func (m *model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	var cmds []tea.Cmd

	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = msg.Width
		m.height = msg.Height
		logHeight := m.height - 22
		if logHeight < 4 {
			logHeight = 4
		}
		logWidth := m.width - 4
		if logWidth < 20 {
			logWidth = 20
		}
		m.viewport = viewport.New(logWidth, logHeight)
		m.viewport.SetContent(strings.Join(m.logLines, "\n"))
		m.viewport.GotoBottom()
		return m, nil

	case logLineMsg:
		m.applyRuntimeValidationFromLogLine(string(msg))
		m.logLines = append(m.logLines, string(msg))
		m.viewport.SetContent(strings.Join(m.logLines, "\n"))
		m.viewport.GotoBottom()
		return m, nil

	case processExitMsg:
		if m.autotuneActive && m.autotuneSession != nil && msg.instanceID == m.autotuneSession.ActiveInstanceID {
			result := autotuneRunResult{
				Candidate:       m.autotuneSession.Candidates[m.autotuneSession.CandidateIndex],
				FailureReason:   "实例进程异常退出",
				LaunchSucceeded: false,
			}
			result.Score = scoreAutotuneResult(result)
			m.autotuneSession.Results = append(m.autotuneSession.Results, result)
			m.autotuneSession.ActiveInstanceID = 0
			m.autotuneSession.CandidateIndex++
			if nextCmd := m.startNextAutotuneCandidate(); nextCmd != nil {
				return m, nextCmd
			}
		}
		exitMsg := fmt.Sprintf("实例#%d 进程已退出", msg.instanceID)
		if msg.err != nil {
			exitMsg = fmt.Sprintf("实例#%d 进程已退出：%s", msg.instanceID, msg.err)
		}
		m.updateInstance(msg.instanceID, func(inst *managedInstance) {
			inst.cmd = nil
			inst.Status = "已停止"
			inst.HealthStatus = "未运行"
			if msg.err != nil {
				markInstanceStartupFailed(inst, "实例进程异常退出")
			}
		})
		m.writeInstanceLog(msg.instanceID, exitMsg)
		m.logLines = append(m.logLines, "", exitMsg)
		m.viewport.SetContent(strings.Join(m.logLines, "\n"))
		m.viewport.GotoBottom()
		return m, nil

	case healthCheckMsg:
		m.updateInstance(msg.instanceID, func(inst *managedInstance) {
			inst.HealthStatus = msg.status
			if msg.ready {
				inst.Status = "运行中"
			}
			if modelID := primaryModelID(msg.modelIDs); modelID != "" {
				inst.BackendModelID = modelID
				inst.Spec.BackendModelID = modelID
			}
			if !msg.ready && msg.err != nil {
				markInstanceStartupFailed(inst, "API 健康检查失败")
			}
		})
		if !msg.ready && msg.err != nil {
			m.err = fmt.Sprintf("实例#%d API 健康检查失败", msg.instanceID)
		}
		if len(msg.lines) > 0 {
			m.logLines = append(m.logLines, "")
			for _, line := range msg.lines {
				m.writeInstanceLog(msg.instanceID, fmt.Sprintf("[实例#%d] %s", msg.instanceID, line))
				m.logLines = append(m.logLines, fmt.Sprintf("[实例#%d] %s", msg.instanceID, line))
			}
			m.viewport.SetContent(strings.Join(m.logLines, "\n"))
			m.viewport.GotoBottom()
		}
		if msg.ready {
			m.err = ""
		}
		if m.autotuneActive && m.autotuneSession != nil && msg.instanceID == m.autotuneSession.ActiveInstanceID {
			if msg.ready {
				m.benchmarkResults = map[int]benchmarkMeasurement{}
				m.benchmarkQueue = nil
				return m, m.startBenchmarkFor(msg.instanceID)
			}
			result := autotuneRunResult{
				Candidate:       m.autotuneSession.Candidates[m.autotuneSession.CandidateIndex],
				LaunchSucceeded: true,
				HealthSucceeded: false,
				FailureReason:   "健康检查失败",
			}
			if inst := m.managedInstanceByID(msg.instanceID); inst != nil {
				result.Validation = inst.Validation
			}
			result.Score = scoreAutotuneResult(result)
			m.autotuneSession.Results = append(m.autotuneSession.Results, result)
			m.stopAutotuneInstance(msg.instanceID)
			m.autotuneSession.CandidateIndex++
			if nextCmd := m.startNextAutotuneCandidate(); nextCmd != nil {
				return m, nextCmd
			}
		}
		return m, nil

	case benchmarkResultMsg:
		m.updateInstance(msg.instanceID, func(inst *managedInstance) {
			inst.Benchmark = msg.status
		})
		if msg.err == nil {
			m.benchmarkResults[msg.instanceID] = msg.result
		}
		if msg.err != nil {
			m.err = fmt.Sprintf("实例#%d 测速失败", msg.instanceID)
		}
		if len(msg.lines) > 0 {
			m.logLines = append(m.logLines, "")
			for _, line := range msg.lines {
				m.logLines = append(m.logLines, line)
				m.writeInstanceLog(msg.instanceID, line)
			}
			m.viewport.SetContent(strings.Join(m.logLines, "\n"))
			m.viewport.GotoBottom()
		}
		if msg.err == nil {
			m.err = ""
			if inst := m.managedInstanceByID(msg.instanceID); inst != nil {
				m.saveBenchmarkContext(makeBenchmarkContext(*inst, msg.result, time.Now()))
			}
		}
		if m.autotuneActive && m.autotuneSession != nil && msg.instanceID == m.autotuneSession.ActiveInstanceID {
			m.recordAutotuneResult(msg.instanceID, msg.result, msg.err)
			m.stopAutotuneInstance(msg.instanceID)
			m.autotuneSession.CandidateIndex++
			if nextCmd := m.startNextAutotuneCandidate(); nextCmd != nil {
				return m, nextCmd
			}
		}
		if len(m.benchmarkQueue) > 0 {
			nextID := m.benchmarkQueue[0]
			m.benchmarkQueue = m.benchmarkQueue[1:]
			if nextCmd := m.startBenchmarkFor(nextID); nextCmd != nil {
				return m, nextCmd
			}
		}
		m.benchmarkActive = false
		if len(m.benchmarkResults) > 1 {
			m.appendBenchmarkSummary()
		}
		return m, nil

	case playgroundResponseMsg:
		m.playgroundBusy = false
		if msg.err != nil {
			m.err = fmt.Sprintf("实例#%d Playground 请求失败", msg.instanceID)
			m.playgroundOutput = "错误：" + msg.err.Error()
			if inst := m.managedInstanceByID(msg.instanceID); inst != nil {
				m.writeInstanceLog(msg.instanceID, fmt.Sprintf("实例#%d Playground 失败：%s", msg.instanceID, msg.err))
			}
			return m, nil
		}
		m.err = ""
		m.playgroundOutput = msg.content
		m.writeInstanceLog(msg.instanceID, fmt.Sprintf("实例#%d Playground 响应（%.2fs）", msg.instanceID, msg.latency.Seconds()))
		m.writeInstanceLog(msg.instanceID, msg.content)
		m.logLines = append(m.logLines, "", fmt.Sprintf("实例#%d Playground 完成：%.2fs", msg.instanceID, msg.latency.Seconds()))
		m.viewport.SetContent(strings.Join(m.logLines, "\n"))
		m.viewport.GotoBottom()
		return m, nil

	case modelsScannedMsg:
		m.modelsLoading = false
		m.localModels = msg.models
		m.syncModelIndex()
		return m, m.queueMetadataLoad()

	case modelMetadataMsg:
		if msg.path != m.metadataPath {
			return m, nil
		}
		m.metadataLoading = false
		if msg.err != nil {
			m.metadata = modelMetadata{}
			m.metadataErr = msg.err.Error()
			if !m.profileLoaded {
				m.inputs.stopSequence.SetValue("")
				m.inputs.temperature.SetValue("")
				m.inputs.topK.SetValue("")
				m.inputs.topP.SetValue("")
				m.inputs.repeatPenalty.SetValue("")
			}
			return m, nil
		}
		m.applyMetadata(msg.meta)
		return m, nil

	case tea.KeyMsg:
		key := msg.String()

		// Global keys
		switch key {
		case "ctrl+c":
			if m.hasRunningInstances() {
				m.stopAllInstances()
			}
			m.saveCurrentState()
			m.closeAllInstanceLogs()
			return m, tea.Quit
		case "ctrl+e":
			m.exportCommandsToLog()
			return m, nil
		case "ctrl+r":
			m.exportBenchmarkResultsToLog()
			return m, nil
		case "ctrl+w":
			name, err := m.saveCurrentInstancesAsWorkflow()
			if err != nil {
				m.err = err.Error()
				return m, nil
			}
			m.err = ""
			m.logLines = append(m.logLines, "", "工作流已保存："+name)
			m.viewport.SetContent(strings.Join(m.logLines, "\n"))
			m.viewport.GotoBottom()
			return m, nil
		case "ctrl+g":
			m.showWorkflows = !m.showWorkflows
			if m.showWorkflows {
				m.showFavs = false
				m.showPlayground = false
				m.playgroundInput.Blur()
				if m.workflowCursor >= len(m.cfg.Workflows) {
					m.workflowCursor = len(m.cfg.Workflows) - 1
				}
				if m.workflowCursor < 0 {
					m.workflowCursor = 0
				}
			}
			return m, nil
		case "ctrl+y":
			m.copyLogsToClipboard()
			return m, nil
		case "ctrl+p":
			m.showPlayground = !m.showPlayground
			m.playgroundBusy = false
			if m.showPlayground {
				m.playgroundInput.Focus()
			} else {
				m.playgroundInput.Blur()
			}
			return m, nil
		case "ctrl+u":
			if m.autotuneActive {
				m.err = "已有自动调优任务进行中"
				return m, nil
			}
			return m, m.startAutotuneForSelectedModel()
		case "ctrl+a":
			m.applyBestAutotuneCandidate()
			return m, nil
		case "ctrl+l":
			return m, m.replayLatestBenchmarkContext()
		case "ctrl+t":
			if m.benchmarkActive {
				m.err = "已有测速任务进行中"
				return m, nil
			}
			if inst := m.selectedRunningInstance(); inst != nil {
				m.benchmarkResults = map[int]benchmarkMeasurement{}
				m.benchmarkQueue = nil
				return m, m.startBenchmarkFor(inst.ID)
			}
			m.err = "请选择一个运行中的实例进行测速"
			return m, nil
		case "ctrl+b":
			if m.benchmarkActive {
				m.err = "已有测速任务进行中"
				return m, nil
			}
			ids := m.runningInstanceIDs()
			if len(ids) == 0 {
				m.err = "当前没有运行中的实例可测速"
				return m, nil
			}
			m.benchmarkResults = map[int]benchmarkMeasurement{}
			m.benchmarkQueue = append([]int{}, ids[1:]...)
			m.logLines = append(m.logLines, "", fmt.Sprintf("开始批量测速，共 %d 个实例（逐个执行）", len(ids)))
			m.viewport.SetContent(strings.Join(m.logLines, "\n"))
			m.viewport.GotoBottom()
			return m, m.startBenchmarkFor(ids[0])
		case "esc":
			if m.showWorkflows {
				m.showWorkflows = false
				return m, nil
			}
			if m.showFavs {
				m.showFavs = false
				return m, nil
			}
			if m.showPlayground {
				m.showPlayground = false
				m.playgroundInput.Blur()
				return m, nil
			}
		}

		if m.showPlayground {
			if key == "enter" {
				if m.playgroundBusy {
					m.err = "Playground 请求进行中"
					return m, nil
				}
				inst := m.selectedRunningInstance()
				if inst == nil {
					m.err = "请选择一个运行中的实例用于 Playground"
					return m, nil
				}
				prompt := strings.TrimSpace(m.playgroundInput.Value())
				if prompt == "" {
					m.err = "请输入 Playground 提示词"
					return m, nil
				}
				m.playgroundBusy = true
				m.err = ""
				m.playgroundOutput = "请求中..."
				m.writeInstanceLog(inst.ID, "Playground 提示词："+prompt)
				return m, runPlaygroundCmd(*inst, prompt)
			}
			var cmd tea.Cmd
			m.playgroundInput, cmd = m.playgroundInput.Update(msg)
			return m, cmd
		}

		// Workflows overlay
		if m.showWorkflows {
			switch key {
			case "up", "k":
				if m.workflowCursor > 0 {
					m.workflowCursor--
				}
			case "down", "j":
				if m.workflowCursor < len(m.cfg.Workflows)-1 {
					m.workflowCursor++
				}
			case "enter":
				if len(m.cfg.Workflows) > 0 {
					m.showWorkflows = false
					return m, m.launchWorkflow(m.workflowCursor)
				}
			case "d", "backspace":
				if len(m.cfg.Workflows) > 0 {
					m.removeWorkflow(m.workflowCursor)
					if m.workflowCursor >= len(m.cfg.Workflows) && m.workflowCursor > 0 {
						m.workflowCursor--
					}
				}
			}
			return m, nil
		}

		// Favorites overlay
		if m.showFavs {
			switch key {
			case "up", "k":
				if m.favCursor > 0 {
					m.favCursor--
				}
			case "down", "j":
				if m.favCursor < len(m.favorites)-1 {
					m.favCursor++
				}
			case "enter":
				if m.favCursor < len(m.favorites) {
					m.inputs.model.SetValue(m.favorites[m.favCursor])
					m.syncModelIndex()
					m.showFavs = false
					return m, m.queueMetadataLoad()
				}
			case "d", "backspace":
				m.removeFavorite(m.favCursor)
				if m.favCursor >= len(m.favorites) && m.favCursor > 0 {
					m.favCursor--
				}
				if len(m.favorites) == 0 {
					m.showFavs = false
				}
			}
			return m, nil
		}

		// Model field: up/down cycle through discovered models
		if m.focus == fieldModel && len(m.localModels) > 0 {
			switch key {
			case "up":
				if m.modelIndex <= 0 {
					m.modelIndex = len(m.localModels) - 1
				} else {
					m.modelIndex--
				}
				m.inputs.model.SetValue(m.localModels[m.modelIndex].path)
				return m, m.queueMetadataLoad()
			case "down":
				if m.modelIndex >= len(m.localModels)-1 {
					m.modelIndex = 0
				} else {
					m.modelIndex++
				}
				m.inputs.model.SetValue(m.localModels[m.modelIndex].path)
				return m, m.queueMetadataLoad()
			}
		}

		// Form navigation
		switch key {
		case "tab":
			m.focus++
			if m.focus >= fieldCount {
				m.focus = 0
			}
			m.focusInput()
			return m, nil
		case "shift+tab":
			m.focus--
			if m.focus < 0 {
				m.focus = fieldCount - 1
			}
			m.focusInput()
			return m, nil
		case "ctrl+f":
			if m.focus == fieldModel && len(m.favorites) > 0 {
				m.showFavs = true
				m.favCursor = 0
				return m, nil
			}
		}

		// Field-specific keys
		switch m.focus {
		case fieldCtx:
			switch key {
			case "left", "h", "down":
				if m.ctxIndex > 0 {
					m.ctxIndex--
				}
			case "right", "l", "up":
				if m.ctxIndex < len(ctxSizes)-1 {
					m.ctxIndex++
				}
			}
			return m, nil
		case fieldCacheTypeK:
			switch key {
			case "left", "h", "down":
				m.inputs.cacheTypeK.SetValue(cycleCacheType(m.inputs.cacheTypeK.Value(), -1))
				return m, nil
			case "right", "l", "up":
				m.inputs.cacheTypeK.SetValue(cycleCacheType(m.inputs.cacheTypeK.Value(), 1))
				return m, nil
			}
		case fieldCacheTypeV:
			switch key {
			case "left", "h", "down":
				m.inputs.cacheTypeV.SetValue(cycleCacheType(m.inputs.cacheTypeV.Value(), -1))
				return m, nil
			case "right", "l", "up":
				m.inputs.cacheTypeV.SetValue(cycleCacheType(m.inputs.cacheTypeV.Value(), 1))
				return m, nil
			}
		case fieldOverflowMode:
			if key == "enter" || key == " " || key == "left" || key == "right" || key == "up" || key == "down" {
				if m.overflowMode == "reject" {
					m.overflowMode = "shift"
				} else {
					m.overflowMode = "reject"
				}
				return m, nil
			}
		case fieldLaunchMode:
			if key == "enter" || key == " " || key == "left" || key == "right" || key == "up" || key == "down" {
				m.launchMode = toggleLaunchMode(m.launchMode)
				return m, nil
			}
		case fieldSWAFull:
			if key == "enter" || key == " " || key == "up" || key == "down" {
				m.swaFull = !m.swaFull
				return m, nil
			}
		case fieldFlashAttn:
			if key == "enter" || key == " " || key == "up" || key == "down" {
				m.flashAttn = !m.flashAttn
				return m, nil
			}
		case fieldBenchmarkPreset:
			switch key {
			case "left", "h", "down":
				m.benchmarkPresetIndex = cycleBenchmarkPresetIndex(m.benchmarkPresetIndex, -1)
				return m, nil
			case "right", "l", "up":
				m.benchmarkPresetIndex = cycleBenchmarkPresetIndex(m.benchmarkPresetIndex, 1)
				return m, nil
			}
		case fieldInstances:
			if len(m.instances) == 0 {
				return m, nil
			}
			switch key {
			case "up", "k":
				m.moveSelectedInstance(-1)
			case "down", "j":
				m.moveSelectedInstance(1)
			case "enter", "x":
				if inst := m.selectedRunningInstance(); inst != nil {
					m.stopInstance(inst.ID)
				}
			}
			return m, nil
		case fieldLaunch:
			if key == "enter" {
				cmd := m.launch()
				return m, cmd
			}
		case fieldStop:
			switch key {
			case "up", "k":
				m.moveSelectedInstance(-1)
				return m, nil
			case "down", "j":
				m.moveSelectedInstance(1)
				return m, nil
			case "enter":
				if inst := m.selectedRunningInstance(); inst != nil {
					m.stopInstance(inst.ID)
				}
				return m, nil
			}
		}
	}

	// Update focused text input
	inputs := m.inputs.list()
	if m.focus >= 0 && m.focus < len(inputs) && m.focus != fieldCacheTypeK && m.focus != fieldCacheTypeV {
		var cmd tea.Cmd
		*inputs[m.focus], cmd = inputs[m.focus].Update(msg)
		cmds = append(cmds, cmd)

		// If user typed in the model field, sync index
		if m.focus == fieldModel {
			m.syncModelIndex()
			if metaCmd := m.queueMetadataLoad(); metaCmd != nil {
				cmds = append(cmds, metaCmd)
			}
		}
	}

	// Update viewport (for scroll)
	if m.focus >= fieldLaunch {
		var cmd tea.Cmd
		m.viewport, cmd = m.viewport.Update(msg)
		cmds = append(cmds, cmd)
	}

	return m, tea.Batch(cmds...)
}

func (m *model) View() string {
	if m.width == 0 {
		return "加载中..."
	}

	var top strings.Builder

	// Title
	top.WriteString(titleStyle.Render("  llamapad"))
	top.WriteString("  ")
	if m.hasRunningInstances() {
		top.WriteString(statusRunning.Render(fmt.Sprintf("运行中 %d", m.activeInstanceCount())))
	} else {
		top.WriteString(statusStopped.Render("已停止"))
	}
	if status := m.overallHealthStatus(); status != "" {
		top.WriteString("  ")
		top.WriteString(hintStyle.Render("API: " + status))
	}
	top.WriteString("\n\n")

	// Model field with hint
	{
		lbl := labelStyle.Render("模型")
		if m.focus == fieldModel {
			lbl = activeLabel.Render("模型")
		}
		hint := ""
		if m.modelsLoading {
			hint = hintStyle.Render(" 扫描中...")
		} else if len(m.localModels) > 0 {
			if m.modelIndex >= 0 {
				hint = hintStyle.Render(fmt.Sprintf(" (%d/%d) %s",
					m.modelIndex+1, len(m.localModels),
					m.localModels[m.modelIndex].display))
			} else {
				hint = hintStyle.Render(fmt.Sprintf(" （本地 %d 个）", len(m.localModels)))
			}
		}
		top.WriteString("  " + lbl + m.inputs.model.View() + "\n")
		if hint != "" {
			top.WriteString("  " + labelStyle.Render("") + hint + "\n")
		}
		if m.metadataLoading {
			top.WriteString("  " + labelStyle.Render("") + hintStyle.Render(" 读取模型元数据中...") + "\n")
		} else if m.metadataErr != "" {
			top.WriteString("  " + labelStyle.Render("") + hintStyle.Render(" 元数据读取失败："+m.metadataErr) + "\n")
		} else if m.metadata.Architecture != "" || m.metadata.ContextLength > 0 || m.metadata.ChatTemplate != "" || m.metadata.StopSequence != "" || m.metadata.RecommendedTemp != "" || m.metadata.RecommendedTopK != "" || m.metadata.RecommendedTopP != "" || m.metadata.RecommendedRepeat != "" || m.currentMMProjPath != "" {
			parts := make([]string, 0, 13)
			if m.metadata.Architecture != "" {
				parts = append(parts, "架构: "+m.metadata.Architecture)
			}
			if m.metadata.QuantLabel != "" {
				parts = append(parts, "量化: "+m.metadata.QuantLabel)
			}
			if m.metadata.FileSizeBytes > 0 {
				parts = append(parts, fmt.Sprintf("文件: %.1f GB", float64(m.metadata.FileSizeBytes)/float64(1<<30)))
			}
			if m.metadata.ContextLength > 0 {
				parts = append(parts, fmt.Sprintf("上限上下文: %d", m.metadata.ContextLength))
			}
			if m.metadata.ChatTemplate != "" {
				parts = append(parts, "聊天模板: 已检测")
			}
			if m.metadata.StopSequence != "" {
				parts = append(parts, "停止词: "+m.metadata.StopSequence)
			}
			if m.metadata.RecommendedTemp != "" {
				parts = append(parts, "温度: "+m.metadata.RecommendedTemp)
			}
			if m.metadata.RecommendedTopK != "" {
				parts = append(parts, "Top-K: "+m.metadata.RecommendedTopK)
			}
			if m.metadata.RecommendedTopP != "" {
				parts = append(parts, "Top-P: "+m.metadata.RecommendedTopP)
			}
			if m.metadata.RecommendedRepeat != "" {
				parts = append(parts, "重复惩罚: "+m.metadata.RecommendedRepeat)
			}
			if m.metadata.Source != "" {
				parts = append(parts, "来源: "+m.metadata.Source)
			}
			if m.currentMMProjPath != "" {
				parts = append(parts, "多模态: 已匹配 mmproj")
			}
			if _, kvGiB, totalGiB, budgetGiB := m.estimatedMemoryGiB(); kvGiB > 0 {
				parts = append(parts, fmt.Sprintf("预计KV: %.1f GB", kvGiB))
				parts = append(parts, fmt.Sprintf("预计总占用: %.1f GB", totalGiB))
				if budgetGiB > 0 {
					parts = append(parts, fmt.Sprintf("保守预算: %.1f GB", budgetGiB))
				}
			}
			top.WriteString("  " + labelStyle.Render("") + hintStyle.Render(" "+strings.Join(parts, "  ")) + "\n")
		}
		for _, warning := range m.effectiveRiskWarnings() {
			top.WriteString("  " + labelStyle.Render("") + warnStyle.Render(" 风险提示："+warning) + "\n")
		}
		if summary := m.autoTuningSummary(); summary != "" {
			top.WriteString("  " + labelStyle.Render("") + hintStyle.Render(" "+summary) + "\n")
		}
		if summary := m.benchmarkContextSummary(); summary != "" {
			top.WriteString("  " + labelStyle.Render("") + hintStyle.Render(" "+summary) + "\n")
		}
		if recommendation, ok := m.currentAutotuneRecommendation(); ok {
			top.WriteString("  " + labelStyle.Render("") + hintStyle.Render(" 历史推荐："+recommendation.Summary) + "\n")
		}
	}

	// Other form fields
	otherFields := []struct {
		label string
		view  string
		idx   int
	}{
		{"地址", m.inputs.host.View(), fieldHost},
		{"端口", m.inputs.port.View(), fieldPort},
		{"GPU层", m.inputs.ngl.View(), fieldNGL},
		{"并发预测", m.inputs.parallel.View(), fieldParallel},
		{"批处理大小", m.inputs.batchSize.View(), fieldBatchSize},
		{"物理批处理(高级)", m.inputs.ubatchSize.View(), fieldUBatchSize},
		{"CPU线程", m.inputs.threads.View(), fieldThreads},
		{"批处理线程", m.inputs.threadsBatch.View(), fieldThreadsBatch},
		{"Cache-K", renderCacheTypeSelector(m.inputs.cacheTypeK.Value()), fieldCacheTypeK},
		{"Cache-V", renderCacheTypeSelector(m.inputs.cacheTypeV.Value()), fieldCacheTypeV},
		{"停止词", m.inputs.stopSequence.View(), fieldStopSequence},
		{"温度", m.inputs.temperature.View(), fieldTemp},
		{"Top-K", m.inputs.topK.View(), fieldTopK},
		{"Top-P", m.inputs.topP.View(), fieldTopP},
		{"重复惩罚", m.inputs.repeatPenalty.View(), fieldRepeatPenalty},
	}
	for _, f := range otherFields {
		lbl := labelStyle.Render(f.label)
		if m.focus == f.idx {
			lbl = activeLabel.Render(f.label)
		}
		top.WriteString("  " + lbl + f.view + "\n")
	}
	if strings.TrimSpace(m.inputs.stopSequence.Value()) != "" {
		top.WriteString("  " + labelStyle.Render("") + hintStyle.Render(" 停止词建议在 API 请求的 stop 字段中使用") + "\n")
	}

	// Context size selector
	{
		lbl := labelStyle.Render("启动模式")
		if m.focus == fieldLaunchMode {
			lbl = activeLabel.Render("启动模式")
		}
		tog := toggleOff.Render("[ 标准 ]")
		if normalizeLaunchMode(m.launchMode) == launchModeMinimal {
			tog = toggleOn.Render("[ 最少参数 ]")
		}
		top.WriteString("  " + lbl + tog + "\n")
	}

	// Context size selector
	{
		lbl := labelStyle.Render("上下文长度")
		if m.focus == fieldCtx {
			lbl = activeLabel.Render("上下文长度")
		}
		var ctxParts []string
		for i, s := range ctxSizes {
			label := strconv.Itoa(s)
			if i == m.ctxIndex {
				ctxParts = append(ctxParts, lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("39")).Render("["+label+"]"))
			} else {
				ctxParts = append(ctxParts, lipgloss.NewStyle().Foreground(lipgloss.Color("241")).Render(" "+label+" "))
			}
		}
		top.WriteString("  " + lbl + strings.Join(ctxParts, " ") + "\n")
	}

	// Context overflow mode
	{
		lbl := labelStyle.Render("上下文溢出")
		if m.focus == fieldOverflowMode {
			lbl = activeLabel.Render("上下文溢出")
		}
		mode := overflowModeLabel(m.overflowMode)
		top.WriteString("  " + lbl + hintStyle.Render(mode) + "\n")
	}

	// Toggle: SWA Full
	{
		lbl := labelStyle.Render("--swa-full")
		if m.focus == fieldSWAFull {
			lbl = activeLabel.Render("--swa-full")
		}
		tog := toggleOff.Render("[ off ]")
		if m.swaFull {
			tog = toggleOn.Render("[  on ]")
		}
		top.WriteString("  " + lbl + tog + "\n")
	}

	// Toggle: Flash Attn
	{
		lbl := labelStyle.Render("--flash-attn")
		if m.focus == fieldFlashAttn {
			lbl = activeLabel.Render("--flash-attn")
		}
		tog := toggleOff.Render("[ off ]")
		if m.flashAttn {
			tog = toggleOn.Render("[  on ]")
		}
		top.WriteString("  " + lbl + tog + "\n")
	}

	// Benchmark preset selector
	{
		preset := m.currentBenchmarkPreset()
		lbl := labelStyle.Render("测速模板")
		if m.focus == fieldBenchmarkPreset {
			lbl = activeLabel.Render("测速模板")
		}
		top.WriteString("  " + lbl + hintStyle.Render(preset.Name) + "\n")
		top.WriteString("  " + labelStyle.Render("") + hintStyle.Render(" "+preset.Description) + "\n")
	}

	// Managed instances
	{
		lbl := labelStyle.Render("实例列表")
		if m.focus == fieldInstances {
			lbl = activeLabel.Render("实例列表")
		}
		top.WriteString("  " + lbl)
		if len(m.instances) == 0 {
			top.WriteString(hintStyle.Render(" 暂无实例"))
			top.WriteString("\n")
		} else {
			top.WriteString("\n")
			for i, inst := range m.instances {
				prefix := "    "
				style := hintStyle
				if i == m.selectedInstance {
					prefix = "  > "
					style = lipgloss.NewStyle().Foreground(lipgloss.Color("39")).Bold(true)
				}
				statusText := inst.Status
				if inst.HealthStatus != "" {
					statusText += " / " + inst.HealthStatus
				}
				if inst.Benchmark != "" {
					statusText += " / " + inst.Benchmark
				}
				if inst.BackendModelID != "" {
					statusText += " / 模型ID: " + inst.BackendModelID
				}
				line := fmt.Sprintf("#%d  %s  %s:%s  %s", inst.ID, inst.DisplayName, inst.Host, inst.Port, statusText)
				top.WriteString(prefix + style.Render(line) + "\n")
			}
		}
	}
	if details := m.selectedBenchmarkDetailsView(); details != "" {
		top.WriteString("\n")
		for _, line := range strings.Split(details, "\n") {
			top.WriteString("  " + line + "\n")
		}
	}
	if comparison := m.benchmarkComparisonView(); comparison != "" {
		top.WriteString("\n")
		for _, line := range strings.Split(comparison, "\n") {
			top.WriteString("  " + line + "\n")
		}
	}

	top.WriteString("\n")

	// Buttons
	{
		launch := btnStyle.Render("启动")
		if m.focus == fieldLaunch {
			launch = btnActive.Render("启动")
		} else {
			launch = btnStyle.Render("启动")
		}

		stop := btnDisabled.Render("停止")
		if m.selectedRunningInstance() != nil && m.focus == fieldStop {
			stop = btnDanger.Render("停止")
		} else if m.selectedRunningInstance() != nil {
			stop = btnStyle.Render("停止")
		}

		top.WriteString("  " + launch + "  " + stop)
	}

	// Error
	if m.err != "" {
		top.WriteString("  " + errorStyle.Render(m.err))
	}
	top.WriteString("\n\n")

	// Help line
	help := "tab: 下一个字段  shift+tab: 上一个字段"
	if m.focus == fieldModel {
		if len(m.localModels) > 0 {
			help += "  上/下: 浏览模型"
		}
		if len(m.favorites) > 0 {
			help += "  ctrl+f: 收藏夹"
		}
	}
	if m.focus == fieldCtx {
		help += "  左/右: 选择"
	}
	if m.focus == fieldLaunchMode {
		help += "  左/右: 切换"
	}
	if m.focus == fieldCacheTypeK || m.focus == fieldCacheTypeV {
		help += "  左/右: 选择缓存类型"
	}
	if m.focus == fieldBenchmarkPreset {
		help += "  左/右: 切换测速模板"
	}
	if m.focus == fieldInstances && len(m.instances) > 0 {
		help += "  上/下: 选择实例"
	}
	help += "  ctrl+e: 导出命令  ctrl+r: 导出测速结果  ctrl+u: 自动调优  ctrl+a: 应用最佳参数  ctrl+l: 复跑最近基准  ctrl+y: 复制日志  ctrl+t: 单实例测速  ctrl+b: 批量测速  ctrl+p: Playground  ctrl+w: 保存工作流  ctrl+g: 工作流面板  ctrl+c: 退出"
	helpLine := renderWrappedHelpLine(help, m.width)

	// Favorites overlay
	overlay := ""
	if m.showWorkflows {
		var overlayBuilder strings.Builder
		overlayBuilder.WriteString("\n\n")
		overlayBuilder.WriteString("  " + favStyle.Render("工作流") + "  " + helpStyle.Render("enter: 启动  d: 删除  esc/ctrl+g: 关闭") + "\n")
		if len(m.cfg.Workflows) == 0 {
			overlayBuilder.WriteString("   （暂无已保存工作流）\n")
		} else {
			for i, workflow := range m.cfg.Workflows {
				prefix := "   "
				if i == m.workflowCursor {
					prefix = " > "
				}
				style := lipgloss.NewStyle().Foreground(lipgloss.Color("252"))
				if i == m.workflowCursor {
					style = lipgloss.NewStyle().Foreground(lipgloss.Color("214")).Bold(true)
				}
				line := fmt.Sprintf("%s  [%d 个实例]", workflow.Name, len(workflow.Instances))
				overlayBuilder.WriteString(prefix + style.Render(line) + "\n")
			}
		}
		overlay = overlayBuilder.String()
	}
	if m.showFavs && len(m.favorites) > 0 {
		var overlayBuilder strings.Builder
		overlayBuilder.WriteString("\n\n")
		overlayBuilder.WriteString("  " + favStyle.Render("收藏夹") + "  " + helpStyle.Render("enter: 选择  d: 删除  esc: 关闭") + "\n")
		for i, f := range m.favorites {
			prefix := "   "
			if i == m.favCursor {
				prefix = " > "
			}
			style := lipgloss.NewStyle().Foreground(lipgloss.Color("252"))
			if i == m.favCursor {
				style = lipgloss.NewStyle().Foreground(lipgloss.Color("214")).Bold(true)
			}
			overlayBuilder.WriteString(prefix + style.Render(f) + "\n")
		}
		overlay = overlayBuilder.String()
	}
	if m.showPlayground {
		var overlayBuilder strings.Builder
		overlayBuilder.WriteString("\n\n")
		overlayBuilder.WriteString("  " + favStyle.Render("Prompt Playground") + "  " + helpStyle.Render("enter: 发送  esc/ctrl+p: 关闭  继承当前实例参数") + "\n")
		selected := m.selectedRunningInstance()
		instanceLabel := "未选择运行中的实例"
		if selected != nil {
			instanceLabel = fmt.Sprintf("实例#%d %s:%s", selected.ID, selected.Host, selected.Port)
		}
		overlayBuilder.WriteString("  " + hintStyle.Render("目标: "+instanceLabel) + "\n")
		status := "空闲"
		if m.playgroundBusy {
			status = "请求中"
		}
		overlayBuilder.WriteString("  " + hintStyle.Render("状态: "+status) + "\n")
		overlayBuilder.WriteString("  " + labelStyle.Render("提示词") + m.playgroundInput.View() + "\n")
		output := strings.TrimSpace(m.playgroundOutput)
		if output == "" {
			output = "（暂无响应）"
		}
		overlayBuilder.WriteString("  " + labelStyle.Render("回复") + output + "\n")
		overlay = overlayBuilder.String()
	}

	reservedHeight := lipgloss.Height(top.String()) + 1 + lipgloss.Height(helpLine) + lipgloss.Height(overlay)
	viewportHeight := m.height - reservedHeight
	if viewportHeight < 3 {
		viewportHeight = 3
	}
	m.viewport.Height = viewportHeight

	// Log viewport
	logWidth := m.width - 4
	if logWidth < 20 {
		logWidth = 20
	}
	m.viewport.Width = logWidth

	var b strings.Builder
	b.WriteString(top.String())
	b.WriteString("  " + logBorder.Width(logWidth).Render(m.viewport.View()))
	b.WriteString("\n")
	b.WriteString(helpLine)
	b.WriteString(overlay)

	return b.String()
}

func main() {
	m := initialModel()
	p := tea.NewProgram(m, tea.WithAltScreen(), tea.WithMouseCellMotion())
	m.program = p

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sigCh
		if m.hasRunningInstances() {
			m.stopAllInstances()
		}
		m.closeAllInstanceLogs()
		p.Quit()
	}()

	if _, err := p.Run(); err != nil {
		fmt.Fprintf(os.Stderr, "错误：%v\n", err)
		os.Exit(1)
	}
}
