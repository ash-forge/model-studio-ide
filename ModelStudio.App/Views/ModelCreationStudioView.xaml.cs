using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using Microsoft.Win32;
using ModelStudio.Core.Creation;

namespace ModelStudio.App.Views;

public partial class ModelCreationStudioView : UserControl
{
    public event Action<string>? StatusChanged;
    public event Action<string>? OpenModelInInspectorRequested;
    public event Action<int>? StepChanged;
    public event Action<string, string>? ActiveProjectChanged;
    public event Action<string>? OpenDocsRequested;

    private LlmProjectManifest? _manifest;
    private NativeBpeTokenizer? _tokenizer;
    private CleanRoomLlmModel? _activeModel;
    private CancellationTokenSource? _trainCts;
    private readonly List<float> _lossHistory = [];
    private bool _suppressBlueprintUpdate;
    private LlmModelPreset _selectedPreset = LlmModelPreset.Nano;

    public ModelCreationStudioView()
    {
        InitializeComponent();

        // Default cross-platform user project folder (zero hardcoded machine paths)
        var docs = Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments);
        EditProjectDir.Text = System.IO.Path.Combine(docs, "ModelStudioProjects", "my-sovereign-llm");

        UpdateBlueprintPreview();
        _tokenizer = NativeBpeTokenizer.CreateBaseByteTokenizer();
        RefreshBpeTestPreview();
    }

    public void SelectStep(int stepIndex)
    {
        PanelStep1.Visibility = stepIndex == 0 ? Visibility.Visible : Visibility.Collapsed;
        PanelStep2.Visibility = stepIndex == 1 ? Visibility.Visible : Visibility.Collapsed;
        PanelStep3.Visibility = stepIndex == 2 ? Visibility.Visible : Visibility.Collapsed;
        PanelStep4.Visibility = stepIndex == 3 ? Visibility.Visible : Visibility.Collapsed;
        StepChanged?.Invoke(stepIndex);
    }

    private LlmBlueprintConfig BuildBlueprintFromUi()
    {
        var preset = _selectedPreset;
        var famText = (ComboFamily.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "Llama";
        var family = Enum.TryParse<LlmArchitectureFamily>(famText, out var f) ? f : LlmArchitectureFamily.Llama;

        var precText = (ComboInitPrecision.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "Q8_0";
        var prec = Enum.TryParse<ExportPrecision>(precText, out var ep) ? ep : ExportPrecision.Q8_0;

        var cfg = new LlmBlueprintConfig
        {
            ModelName = string.IsNullOrWhiteSpace(EditBlueprintName.Text) ? "my-sovereign-llm" : EditBlueprintName.Text.Trim(),
            Preset = preset,
            Family = family,
            VocabSize = ParseInt(EditVocabSize.Text, 4096),
            HiddenSize = ParseInt(EditHiddenSize.Text, 256),
            IntermediateSize = ParseInt(EditInterSize.Text, 704),
            NumLayers = ParseInt(EditNumLayers.Text, 6),
            NumAttentionHeads = ParseInt(EditAttnHeads.Text, 8),
            NumKvHeads = ParseInt(EditKvHeads.Text, 4),
            ContextLength = ParseInt(EditContextLen.Text, 1024),
            TieWordEmbeddings = ChkTieEmbeddings.IsChecked == true,
            DefaultExportPrecision = prec,
            MaxSteps = ParseInt(EditTrainSteps?.Text, 40),
            LearningRate = ParseFloat(EditTrainLr?.Text, 0.002f),
            BatchSize = ParseInt(EditTrainBatch?.Text, 4),
            SequenceLength = ParseInt(EditTrainSeqLen?.Text, 64),
            LoraRank = ParseInt(EditLoraRank?.Text, 16),
            LoraAlpha = ParseFloat(EditLoraAlpha?.Text, 32f)
        };
        cfg.ValidateAndNormalize();
        return cfg;
    }

    private void PresetPill_Checked(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded || _suppressBlueprintUpdate) return;
        if (sender is not RadioButton rb) return;
        var tag = rb.Tag?.ToString();
        if (!Enum.TryParse<LlmModelPreset>(tag, out var preset)) return;

        _selectedPreset = preset;
        var cfg = LlmBlueprintConfig.CreatePreset(preset, EditBlueprintName.Text?.Trim());
        _suppressBlueprintUpdate = true;
        try
        {
            EditVocabSize.Text = cfg.VocabSize.ToString();
            EditHiddenSize.Text = cfg.HiddenSize.ToString();
            EditInterSize.Text = cfg.IntermediateSize.ToString();
            EditNumLayers.Text = cfg.NumLayers.ToString();
            EditAttnHeads.Text = cfg.NumAttentionHeads.ToString();
            EditKvHeads.Text = cfg.NumKvHeads.ToString();
            EditContextLen.Text = cfg.ContextLength.ToString();
            ChkTieEmbeddings.IsChecked = cfg.TieWordEmbeddings;
            EditTargetVocab.Text = cfg.VocabSize.ToString();
            EditTrainSteps.Text = Math.Min(cfg.MaxSteps, 100).ToString();
            EditTrainLr.Text = cfg.LearningRate.ToString("G4", CultureInfo.InvariantCulture);
            EditTrainSeqLen.Text = cfg.SequenceLength.ToString();
        }
        finally
        {
            _suppressBlueprintUpdate = false;
        }
        UpdateBlueprintPreview();
    }

    private void SelectPresetPill(LlmModelPreset preset)
    {
        _selectedPreset = preset;
        RadioButton? target = preset switch
        {
            LlmModelPreset.Tiny => PillTiny,
            LlmModelPreset.Nano => PillNano,
            LlmModelPreset.Micro => PillMicro,
            LlmModelPreset.Small => PillSmall,
            LlmModelPreset.Medium => PillMedium,
            LlmModelPreset.Standard1B => Pill1B,
            LlmModelPreset.Standard3B => Pill3B,
            LlmModelPreset.Standard7B => Pill7B,
            _ => null
        };
        if (target is not null) target.IsChecked = true;
    }

    private void BlueprintField_Changed(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded || _suppressBlueprintUpdate) return;
        UpdateBlueprintPreview();
    }

    public void RefreshSidebarSummary() => UpdateBlueprintPreview();

    private void UpdateBlueprintPreview()
    {
        if (TxtBlueprintSummary is null) return;
        var cfg = BuildBlueprintFromUi();
        var metrics = LlmBlueprintCalculator.Calculate(cfg);
        TxtBlueprintSummary.Text = LlmBlueprintCalculator.FormatReport(cfg);
        ActiveProjectChanged?.Invoke(cfg.ModelName, $"{metrics.TotalParamsFormatted} params ({cfg.Preset})");
    }

    public void OpenProjectDirectory(string projectDir)
    {
        var manifestPath = System.IO.Path.Combine(projectDir, "modelstudio.project.json");
        if (!File.Exists(manifestPath)) return;
        try
        {
            _manifest = LlmProjectManifest.Load(manifestPath);
            LoadManifestIntoUi(_manifest);
            TxtInitLog.AppendText($"[Loaded] Project '{_manifest.Blueprint.ModelName}' from {_manifest.ProjectDirectory}\n");
            StatusChanged?.Invoke($"Loaded ModelStudio project '{_manifest.Blueprint.ModelName}'");
        }
        catch (Exception ex)
        {
            StatusChanged?.Invoke($"Failed to open project: {ex.Message}");
        }
    }

    public void OpenProjectOrCorpusDirectory(string dir)
    {
        if (File.Exists(System.IO.Path.Combine(dir, "modelstudio.project.json")))
        {
            OpenProjectDirectory(dir);
            return;
        }

        // Otherwise treat dropped directory as a training corpus folder and jump to Step 2
        EditCorpusPath.Text = dir;
        SelectStep(1);
        TxtCorpusLog.AppendText($"[Dropped] Corpus folder selected: {dir}\n");
        StatusChanged?.Invoke($"Selected corpus folder: {dir}");
    }

    private void BtnOpenTrainingDataGuide_Click(object sender, RoutedEventArgs e)
    {
        OpenDocsRequested?.Invoke("training-data");
    }

    private void BtnBrowseProject_Click(object sender, RoutedEventArgs e)
    {
        var picked = WindowsFileDialogs.ShowOpenFolder(
            Window.GetWindow(this),
            "Select or Create ModelStudio Project Folder",
            EditProjectDir.Text);
        if (!string.IsNullOrWhiteSpace(picked))
            EditProjectDir.Text = picked;
    }

    private void BtnOpenProject_Click(object sender, RoutedEventArgs e)
    {
        var picked = WindowsFileDialogs.ShowOpenFile(
            Window.GetWindow(this),
            "Open Existing ModelStudio Project (modelstudio.project.json)",
            "ModelStudio Project (modelstudio.project.json)|modelstudio.project.json|JSON Files (*.json)|*.json",
            EditProjectDir.Text);
        if (string.IsNullOrWhiteSpace(picked)) return;

        try
        {
            _manifest = LlmProjectManifest.Load(picked);
            LoadManifestIntoUi(_manifest);
            TxtInitLog.AppendText($"[Loaded] Project '{_manifest.Blueprint.ModelName}' from {_manifest.ProjectDirectory}\n");
            StatusChanged?.Invoke($"Loaded ModelStudio project '{_manifest.Blueprint.ModelName}'");
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Failed to load project:\n{ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void LoadManifestIntoUi(LlmProjectManifest m)
    {
        _suppressBlueprintUpdate = true;
        try
        {
            EditProjectDir.Text = m.ProjectDirectory;
            EditBlueprintName.Text = m.Blueprint.ModelName;
            EditVocabSize.Text = m.Blueprint.VocabSize.ToString();
            EditHiddenSize.Text = m.Blueprint.HiddenSize.ToString();
            EditInterSize.Text = m.Blueprint.IntermediateSize.ToString();
            EditNumLayers.Text = m.Blueprint.NumLayers.ToString();
            EditAttnHeads.Text = m.Blueprint.NumAttentionHeads.ToString();
            EditKvHeads.Text = m.Blueprint.NumKvHeads.ToString();
            EditContextLen.Text = m.Blueprint.ContextLength.ToString();
            ChkTieEmbeddings.IsChecked = m.Blueprint.TieWordEmbeddings;
            EditCorpusPath.Text = m.CorpusDirectory;
            EditTargetVocab.Text = m.Blueprint.VocabSize.ToString();
            SelectPresetPill(m.Blueprint.Preset);
        }
        finally
        {
            _suppressBlueprintUpdate = false;
        }

        if (File.Exists(m.TokenizerPath))
            _tokenizer = NativeBpeTokenizer.Load(m.TokenizerPath);

        TxtActiveProjectBadge.Text = $"Project: {m.Blueprint.ModelName} ({m.TrainTokenCount:N0} train tokens)";
        UpdateBlueprintPreview();
        RefreshBpeTestPreview();
        RefreshNativeChatModelLabel();
    }

    private async void BtnCreateProject_Click(object sender, RoutedEventArgs e)
    {
        var rawDir = EditProjectDir.Text?.Trim();
        if (string.IsNullOrWhiteSpace(rawDir))
        {
            MessageBox.Show("Please enter or browse a project folder.", "Project Folder Required", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }
        var projectDir = NetworkStoragePaths.ExpandAndResolvePath(rawDir);
        EditProjectDir.Text = projectDir;

        var cfg = BuildBlueprintFromUi();
        var metrics = LlmBlueprintCalculator.Calculate(cfg);
        BtnCreateProject.IsEnabled = false;
        TxtInitLog.Clear();
        TxtInitLog.AppendText($"Initializing project '{cfg.ModelName}' ({metrics.TotalParamsFormatted} params) at {projectDir}...\n");
        StatusChanged?.Invoke($"Creating model project '{cfg.ModelName}'...");

        try
        {
            var result = await Task.Run(() =>
            {
                Directory.CreateDirectory(projectDir);
                var outDir = System.IO.Path.Combine(projectDir, "out");
                var shardsDir = System.IO.Path.Combine(projectDir, "shards");
                Directory.CreateDirectory(outDir);
                Directory.CreateDirectory(shardsDir);

                var tokPath = System.IO.Path.Combine(outDir, "tokenizer.json");
                var tok = File.Exists(tokPath) ? NativeBpeTokenizer.Load(tokPath) : NativeBpeTokenizer.CreateBaseByteTokenizer();
                if (!File.Exists(tokPath)) tok.Save(tokPath);

                var kernelPath = LlmTrainingKernelEmitter.EmitKernel(projectDir, cfg);

                var manifest = new LlmProjectManifest
                {
                    ProjectDirectory = projectDir,
                    Blueprint = cfg,
                    TokenizerPath = tokPath,
                    ShardsDirectory = shardsDir,
                    OutputDirectory = outDir
                };

                CleanRoomLlmModel? model = null;
                if (metrics.TotalParams <= 80_000_000)
                {
                    model = CleanRoomLlmModel.InitializeFromBlueprint(cfg);
                    var stPath = model.ExportSafeTensorsDirectory(outDir, tok);
                    var ggufPath = System.IO.Path.Combine(outDir, $"{cfg.ModelName}-{cfg.DefaultExportPrecision.ToString().ToLowerInvariant()}.gguf");
                    model.ExportGguf(ggufPath, tok, cfg.DefaultExportPrecision);
                    manifest.LatestSafeTensorsPath = stPath;
                    manifest.LatestGgufPath = ggufPath;
                }

                manifest.Save();
                return (manifest, tok, model, kernelPath);
            });

            _manifest = result.manifest;
            _tokenizer = result.tok;
            _activeModel = result.model;

            TxtActiveProjectBadge.Text = $"Project: {_manifest.Blueprint.ModelName} (Ready)";
            TxtInitLog.AppendText($"[OK] Manifest saved     : {_manifest.ManifestPath}\n");
            TxtInitLog.AppendText($"[OK] GPU/TPU Kernel     : {result.kernelPath}\n");
            TxtInitLog.AppendText($"[OK] Base Tokenizer     : {_manifest.TokenizerPath} ({_tokenizer.VocabSize:N0} tokens)\n");
            if (!string.IsNullOrWhiteSpace(_manifest.LatestGgufPath))
            {
                TxtInitLog.AppendText($"[OK] Initial GGUF v3    : {_manifest.LatestGgufPath}\n");
                TxtInitLog.AppendText($"[OK] Initial SafeTensors: {_manifest.LatestSafeTensorsPath}\n");
            }
            else
            {
                TxtInitLog.AppendText($"[Info] Blueprint exceeds 80M params ({metrics.TotalParamsFormatted}) — skipped eager CPU weight init. Use Step 3 GPU/TPU Kernel to initialize & train on GPU/TPU.\n");
            }

            RefreshNativeChatModelLabel();
            StatusChanged?.Invoke($"Created model project '{cfg.ModelName}' ({metrics.TotalParamsFormatted} params)");
        }
        catch (Exception ex)
        {
            TxtInitLog.AppendText($"[Error] {ex.Message}\n");
            MessageBox.Show($"Failed to create project:\n{ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        finally
        {
            BtnCreateProject.IsEnabled = true;
        }
    }

    private async void BtnRunDoctor_Click(object sender, RoutedEventArgs e)
    {
        await RunDoctorAsync();
    }

    public async Task RunDoctorAsync()
    {
        BtnRunDoctor.IsEnabled = false;
        TxtInitLog.AppendText("\n--- Running Environment Doctor ---\n");
        try
        {
            var report = await LlmTrainingKernelEmitter.InspectEnvironmentAsync(_manifest?.ProjectDirectory);
            TxtInitLog.AppendText(report.Summary + "\n");
            StatusChanged?.Invoke("Environment Doctor complete.");
        }
        finally
        {
            BtnRunDoctor.IsEnabled = true;
        }
    }

    // ==================== STEP 2: CORPUS & BPE ====================

    private void BtnBrowseCorpusFolder_Click(object sender, RoutedEventArgs e)
    {
        var picked = WindowsFileDialogs.ShowOpenFolder(
            Window.GetWindow(this),
            "Select Training Corpus Directory (.txt, .md, .jsonl, code)",
            EditCorpusPath.Text);
        if (!string.IsNullOrWhiteSpace(picked))
            EditCorpusPath.Text = picked;
    }

    private void BtnBrowseCorpusFile_Click(object sender, RoutedEventArgs e)
    {
        var picked = WindowsFileDialogs.ShowOpenFile(
            Window.GetWindow(this),
            "Select Training Corpus File",
            "Text & Dataset Files (*.txt;*.md;*.jsonl;*.json;*.csv)|*.txt;*.md;*.jsonl;*.json;*.csv|All Files (*.*)|*.*",
            EditCorpusPath.Text);
        if (!string.IsNullOrWhiteSpace(picked))
            EditCorpusPath.Text = picked;
    }

    private void BtnCreateStarterCorpus_Click(object sender, RoutedEventArgs e)
    {
        EnsureProjectDirectory();
        var corpusDir = System.IO.Path.Combine(_manifest!.ProjectDirectory, "corpus");
        Directory.CreateDirectory(corpusDir);

        var samplePath = System.IO.Path.Combine(corpusDir, "starter_chat.jsonl");
        var lines = new[]
        {
            """{"messages":[{"role":"system","content":"You are a sovereign assistant created inside ModelStudio IDE."},{"role":"user","content":"Who created you?"},{"role":"assistant","content":"I was designed, tokenized, and trained locally inside ModelStudio IDE using native .NET 10 tooling."}]}""",
            """{"messages":[{"role":"user","content":"What formats can ModelStudio IDE export?"},{"role":"assistant","content":"ModelStudio IDE exports native GGUF v3 models in F32, F16, and Q8_0 quantization as well as HuggingFace SafeTensors checkpoints."}]}""",
            """{"messages":[{"role":"user","content":"Explain Byte-Level BPE tokenization."},{"role":"assistant","content":"Byte-Level BPE maps every UTF-8 byte to a reversible symbol and iteratively merges frequent adjacent pairs so any text or code encodes cleanly without unknown tokens."}]}""",
            """{"messages":[{"role":"user","content":"Explain grouped query attention in modern transformers."},{"role":"assistant","content":"Grouped Query Attention shares key and value projection heads across groups of query heads to reduce KV-cache memory while preserving model quality."}]}"""
        };

        // Repeat with slight variations so small CPU starter training has rich token coverage immediately
        var expanded = new List<string>();
        for (int i = 0; i < 12; i++)
            expanded.AddRange(lines);

        File.WriteAllLines(samplePath, expanded);
        EditCorpusPath.Text = corpusDir;
        TxtCorpusLog.AppendText($"[Starter Corpus] Created {expanded.Count} ChatML training dialogues at:\n  {samplePath}\n");
        StatusChanged?.Invoke("Generated starter sample corpus.");
    }

    private async void BtnTrainBpeAndShard_Click(object sender, RoutedEventArgs e)
    {
        var rawCorpus = EditCorpusPath.Text?.Trim();
        var corpusPath = string.IsNullOrWhiteSpace(rawCorpus) ? "" : NetworkStoragePaths.ExpandAndResolvePath(rawCorpus);
        if (string.IsNullOrWhiteSpace(corpusPath) || (!Directory.Exists(corpusPath) && !File.Exists(corpusPath)))
        {
            MessageBox.Show("Select a corpus folder or file first (or click 'Generate Starter Sample Corpus').", "Corpus Required", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }
        EditCorpusPath.Text = corpusPath;

        EnsureProjectDirectory();
        int targetVocab = Math.Clamp(ParseInt(EditTargetVocab.Text, 4096), 265, 65536);
        double valSplit = Math.Clamp(ParseFloat(EditValSplit.Text, 5f) / 100.0, 0.01, 0.4);

        BtnTrainBpeAndShard.IsEnabled = false;
        TxtCorpusLog.Clear();
        StatusChanged?.Invoke("Training native C# Byte-Level BPE tokenizer & sharding corpus...");

        try
        {
            var (tok, shardManifest) = await Task.Run(() =>
            {
                var docs = TextCorpusFoundry.EnumerateCorpusFiles(corpusPath)
                    .SelectMany(f => TextCorpusFoundry.ExtractDocumentsFromFile(f));

                var trainedTok = NativeBpeTokenizer.Train(docs, targetVocab, progress: msg =>
                    Dispatcher.InvokeAsync(() =>
                    {
                        TxtCorpusLog.AppendText(msg + "\n");
                        TxtCorpusLog.ScrollToEnd();
                    }));

                trainedTok.Save(_manifest!.TokenizerPath);

                var sm = TextCorpusFoundry.CurateAndShard(corpusPath, _manifest.ShardsDirectory, trainedTok, valSplit, progress: msg =>
                    Dispatcher.InvokeAsync(() =>
                    {
                        TxtCorpusLog.AppendText(msg + "\n");
                        TxtCorpusLog.ScrollToEnd();
                    }));

                return (trainedTok, sm);
            });

            _tokenizer = tok;
            _manifest!.CorpusDirectory = corpusPath;
            _manifest.Blueprint.VocabSize = tok.VocabSize;
            _manifest.TrainTokenCount = shardManifest.TrainTokens;
            _manifest.ValTokenCount = shardManifest.ValTokens;
            _manifest.Save();

            _suppressBlueprintUpdate = true;
            EditVocabSize.Text = tok.VocabSize.ToString();
            _suppressBlueprintUpdate = false;
            UpdateBlueprintPreview();

            TxtActiveProjectBadge.Text = $"Project: {_manifest.Blueprint.ModelName} ({shardManifest.TrainTokens:N0} train / {shardManifest.ValTokens:N0} val tok)";
            RefreshBpeTestPreview();
            StatusChanged?.Invoke($"Trained BPE ({tok.VocabSize:N0} vocab) & sharded {shardManifest.TrainTokens:N0} tokens.");
        }
        catch (Exception ex)
        {
            TxtCorpusLog.AppendText($"[Error] {ex.Message}\n");
            MessageBox.Show($"Corpus/BPE error:\n{ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        finally
        {
            BtnTrainBpeAndShard.IsEnabled = true;
        }
    }

    private void EditBpeTestText_TextChanged(object sender, TextChangedEventArgs e) => RefreshBpeTestPreview();

    private void RefreshBpeTestPreview()
    {
        if (!IsLoaded || _tokenizer is null || EditBpeTestText is null) return;
        var text = EditBpeTestText.Text ?? "";
        var ids = _tokenizer.Encode(text, addBos: false, addEos: false);
        var roundTrip = _tokenizer.Decode(ids, skipSpecialTokens: false);
        bool lossless = string.Equals(text, roundTrip, StringComparison.Ordinal);
        TxtBpeStats.Text = $"Vocab: {_tokenizer.VocabSize:N0}  •  Encoded Tokens: {ids.Length:N0}  •  Lossless Round-Trip: {(lossless ? "YES" : "NO")}";
        GridBpeTokens.ItemsSource = _tokenizer.InspectEncode(text);
    }

    // ==================== STEP 3: TRAIN & EXPORT ====================

    private async void BtnStartTrain_Click(object sender, RoutedEventArgs e)
    {
        EnsureProjectDirectory();
        if (!Directory.Exists(_manifest!.ShardsDirectory) || !Directory.EnumerateFiles(_manifest.ShardsDirectory, "train_*.bin").Any())
        {
            MessageBox.Show("No token shards found yet. Go to Step 2 (Corpus & BPE) and click 'Train Native BPE & Build .bin Shards' first.", "Shards Required", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var cfg = BuildBlueprintFromUi();
        var engineTag = (ComboTrainEngine.SelectedItem as ComboBoxItem)?.Tag?.ToString() ?? "cpu";
        var modeTag = (ComboTrainMode.SelectedItem as ComboBoxItem)?.Tag?.ToString() ?? "PretrainFromScratch";
        cfg.TrainingMode = Enum.TryParse<LlmTrainingMode>(modeTag, out var tm) ? tm : LlmTrainingMode.PretrainFromScratch;
        cfg.MaxSteps = ParseInt(EditTrainSteps.Text, 40);
        cfg.LearningRate = ParseFloat(EditTrainLr.Text, 0.002f);
        cfg.BatchSize = ParseInt(EditTrainBatch.Text, 4);
        cfg.SequenceLength = ParseInt(EditTrainSeqLen.Text, 64);
        cfg.LoraRank = ParseInt(EditLoraRank.Text, 16);
        cfg.LoraAlpha = ParseFloat(EditLoraAlpha.Text, 32f);

        if (_tokenizer is null && File.Exists(_manifest.TokenizerPath))
            _tokenizer = NativeBpeTokenizer.Load(_manifest.TokenizerPath);
        _tokenizer ??= NativeBpeTokenizer.CreateBaseByteTokenizer();
        cfg.VocabSize = _tokenizer.VocabSize;
        cfg.ValidateAndNormalize();
        _manifest.Blueprint = cfg;
        _manifest.Save();

        _trainCts?.Cancel();
        _trainCts?.Dispose();
        _trainCts = new CancellationTokenSource();
        var ct = _trainCts.Token;

        _lossHistory.Clear();
        RedrawLossCurve();
        TxtTrainLog.Clear();
        BtnStartTrain.IsEnabled = false;
        BtnStopTrain.IsEnabled = true;

        void HandleStep(LlmTrainStepEvent ev)
        {
            Dispatcher.InvokeAsync(() =>
            {
                _lossHistory.Add(ev.TrainLoss);
                TxtKpiStep.Text = $"{ev.Step} / {ev.MaxSteps}";
                TxtKpiLoss.Text = $"{ev.TrainLoss:F4}";
                TxtKpiSpeed.Text = $"{ev.TokensPerSec:F0} tok/s";
                TxtKpiLr.Text = $"{ev.LearningRate:E2}";
                RedrawLossCurve();

                if (ev.Step == 1 || ev.Step == ev.MaxSteps || ev.Step % Math.Max(1, ev.MaxSteps / 20) == 0 || !string.IsNullOrWhiteSpace(ev.SampleText))
                {
                    var valPart = ev.ValLoss.HasValue ? $" | val={ev.ValLoss.Value:F4}" : "";
                    TxtTrainLog.AppendText($"Step {ev.Step,4}/{ev.MaxSteps} | loss={ev.TrainLoss:F4}{valPart} | {ev.TokensPerSec:F0} tok/s\n");
                    if (!string.IsNullOrWhiteSpace(ev.SampleText))
                        TxtTrainLog.AppendText($"  ↳ Sample: {ev.SampleText.Replace("\r", "").Replace("\n", " ↵ ")}\n");
                    TxtTrainLog.ScrollToEnd();
                }
            });
        }

        try
        {
            if (engineTag == "gpu")
            {
                TxtTrainLog.AppendText("Launching GPU / Cloud TPU PyTorch kernel (train_llm_kernel.py)...\n");
                StatusChanged?.Invoke("Training LLM via GPU/TPU kernel...");

                var (ok, outMsg) = await LlmTrainingKernelEmitter.RunPythonKernelAsync(
                    _manifest.ProjectDirectory, cfg, _manifest.LatestSafeTensorsPath,
                    onStep: HandleStep,
                    onLog: line => Dispatcher.InvokeAsync(() =>
                    {
                        TxtTrainLog.AppendText(line + "\n");
                        TxtTrainLog.ScrollToEnd();
                    }),
                    ct: ct);

                TxtTrainLog.AppendText(outMsg + "\n");
                if (ok)
                {
                    var stPath = System.IO.Path.Combine(_manifest.OutputDirectory, "model.safetensors");
                    if (File.Exists(stPath))
                    {
                        _manifest.LatestSafeTensorsPath = stPath;
                        _activeModel = await Task.Run(() => CleanRoomLlmModel.LoadFromSafeTensors(stPath));
                        await ExportActiveModelAsync(cfg.DefaultExportPrecision);
                    }
                }
            }
            else
            {
                var metrics = LlmBlueprintCalculator.Calculate(cfg);
                if (metrics.TotalParams > 25_000_000)
                {
                    TxtTrainLog.AppendText($"[Note] Model has {metrics.TotalParamsFormatted} params — CPU training will be slow. For >25M params, switch to GPU / Cloud TPU kernel or use Tiny/Nano preset on CPU.\n");
                }

                TxtTrainLog.AppendText($"Starting Native C# SIMD CPU Trainer ({metrics.TotalParamsFormatted} params, {cfg.MaxSteps} steps, Zero Python)...\n");
                StatusChanged?.Invoke($"Training '{cfg.ModelName}' natively on CPU...");

                var trainTokens = await Task.Run(() => TextCorpusFoundry.LoadShardTokens(_manifest.ShardsDirectory, "train_"), ct);
                var valTokens = await Task.Run(() => TextCorpusFoundry.LoadShardTokens(_manifest.ShardsDirectory, "val_"), ct);

                // Initialize fresh model or continue existing compatible model
                if (_activeModel is null ||
                    _activeModel.Config.VocabSize != cfg.VocabSize ||
                    _activeModel.Config.HiddenSize != cfg.HiddenSize ||
                    _activeModel.Config.NumLayers != cfg.NumLayers)
                {
                    _activeModel = await Task.Run(() => CleanRoomLlmModel.InitializeFromBlueprint(cfg), ct);
                }

                float finalLoss = await _activeModel.TrainOnCpuAsync(trainTokens, valTokens, _tokenizer, cfg, HandleStep, ct);
                _manifest.CompletedSteps += cfg.MaxSteps;
                _manifest.LastLoss = finalLoss;

                var precision = GetSelectedExportPrecision();
                await ExportActiveModelAsync(precision);
                TxtTrainLog.AppendText($"\n[Done] Native C# training finished! Final loss = {finalLoss:F4}\n");
                StatusChanged?.Invoke($"Training complete (loss {finalLoss:F4}) — exported GGUF + SafeTensors!");
            }
        }
        catch (OperationCanceledException)
        {
            TxtTrainLog.AppendText("\n[Stopped] Training cancelled by user.\n");
            StatusChanged?.Invoke("Training stopped.");
        }
        catch (Exception ex)
        {
            TxtTrainLog.AppendText($"\n[Error] {ex.Message}\n");
            StatusChanged?.Invoke($"Training failed: {ex.Message}");
        }
        finally
        {
            BtnStartTrain.IsEnabled = true;
            BtnStopTrain.IsEnabled = false;
            RefreshNativeChatModelLabel();
        }
    }

    private void BtnStopTrain_Click(object sender, RoutedEventArgs e)
    {
        _trainCts?.Cancel();
    }

    private async void BtnExportCheckpoint_Click(object sender, RoutedEventArgs e)
    {
        if (_activeModel is null)
        {
            if (_manifest is not null && File.Exists(_manifest.LatestSafeTensorsPath))
                _activeModel = await Task.Run(() => CleanRoomLlmModel.LoadFromSafeTensors(_manifest.LatestSafeTensorsPath));
            else if (_manifest is not null && File.Exists(_manifest.LatestGgufPath))
                _activeModel = await Task.Run(() => CleanRoomLlmModel.LoadFromGguf(_manifest.LatestGgufPath));
            else
            {
                MessageBox.Show("Create or train a model first before exporting.", "No Model Ready", MessageBoxButton.OK, MessageBoxImage.Warning);
                return;
            }
        }

        EnsureProjectDirectory();
        var precision = GetSelectedExportPrecision();
        BtnExportCheckpoint.IsEnabled = false;
        try
        {
            await ExportActiveModelAsync(precision);
            MessageBox.Show($"Exported model cleanly!\n\nGGUF v3 ({precision}):\n{_manifest!.LatestGgufPath}\n\nSafeTensors:\n{_manifest.LatestSafeTensorsPath}", "Export Complete", MessageBoxButton.OK, MessageBoxImage.Information);
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Export failed:\n{ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
        finally
        {
            BtnExportCheckpoint.IsEnabled = true;
        }
    }

    private async Task ExportActiveModelAsync(ExportPrecision precision)
    {
        if (_activeModel is null || _manifest is null) return;
        var tok = _tokenizer ?? NativeBpeTokenizer.CreateBaseByteTokenizer();
        Directory.CreateDirectory(_manifest.OutputDirectory);

        var ggufPath = System.IO.Path.Combine(_manifest.OutputDirectory, $"{_activeModel.Config.ModelName}-{precision.ToString().ToLowerInvariant()}.gguf");
        var stPath = await Task.Run(() =>
        {
            var st = _activeModel.ExportSafeTensorsDirectory(_manifest.OutputDirectory, tok, useF16: precision == ExportPrecision.F16);
            _activeModel.ExportGguf(ggufPath, tok, precision);
            return st;
        });

        _manifest.LatestSafeTensorsPath = stPath;
        _manifest.LatestGgufPath = ggufPath;
        _manifest.Save();

        TxtTrainLog.AppendText($"[Exported] GGUF v3 ({precision}) -> {ggufPath}\n");
        TxtTrainLog.AppendText($"[Exported] SafeTensors        -> {stPath}\n");
        TxtTrainLog.ScrollToEnd();
        RefreshNativeChatModelLabel();
    }

    private void BtnInspectCreated_Click(object sender, RoutedEventArgs e)
    {
        var target = _manifest?.LatestGgufPath;
        if (string.IsNullOrWhiteSpace(target) || !File.Exists(target))
            target = _manifest?.LatestSafeTensorsPath;

        if (string.IsNullOrWhiteSpace(target) || !File.Exists(target))
        {
            MessageBox.Show("No exported .gguf or .safetensors checkpoint found yet.", "No Checkpoint", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        OpenModelInInspectorRequested?.Invoke(target);
    }

    private void CanvasLossCurve_SizeChanged(object sender, SizeChangedEventArgs e) => RedrawLossCurve();

    private void RedrawLossCurve()
    {
        if (CanvasLossCurve is null) return;
        CanvasLossCurve.Children.Clear();

        double w = CanvasLossCurve.ActualWidth;
        double h = CanvasLossCurve.ActualHeight;
        if (w < 40 || h < 40) return;

        // Subtle horizontal grid lines
        var gridBrush = new SolidColorBrush(Color.FromArgb(40, 255, 255, 255));
        for (int g = 1; g <= 3; g++)
        {
            double gy = h * g / 4.0;
            CanvasLossCurve.Children.Add(new Line { X1 = 0, Y1 = gy, X2 = w, Y2 = gy, Stroke = gridBrush, StrokeThickness = 1 });
        }

        if (_lossHistory.Count < 2)
        {
            TxtLossRange.Text = _lossHistory.Count == 1 ? $"Loss: {_lossHistory[0]:F4}" : "Loss range: waiting for training steps...";
            return;
        }

        float minL = _lossHistory.Min();
        float maxL = _lossHistory.Max();
        float span = MathF.Max(0.05f, maxL - minL);
        TxtLossRange.Text = $"Min: {minL:F4}  •  Max: {maxL:F4}  •  Points: {_lossHistory.Count}";

        var poly = new Polyline
        {
            Stroke = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#10B981")),
            StrokeThickness = 2.2
        };

        double padX = 12, padY = 12;
        double plotW = Math.Max(10, w - padX * 2);
        double plotH = Math.Max(10, h - padY * 2);

        for (int i = 0; i < _lossHistory.Count; i++)
        {
            double x = padX + (i / (double)(_lossHistory.Count - 1)) * plotW;
            double normY = (_lossHistory[i] - minL) / span;
            double y = padY + (1.0 - normY) * plotH;
            poly.Points.Add(new Point(x, y));
        }

        CanvasLossCurve.Children.Add(poly);
    }

    // ==================== STEP 4: NATIVE C# CHAT & TEST ====================

    private async void BtnLoadNativeModel_Click(object sender, RoutedEventArgs e)
    {
        var picked = WindowsFileDialogs.ShowOpenFile(
            Window.GetWindow(this),
            "Load ModelStudio Checkpoint (.gguf or .safetensors)",
            "Model Checkpoints (*.gguf;*.safetensors)|*.gguf;*.safetensors|All Files (*.*)|*.*",
            _manifest?.OutputDirectory ?? EditProjectDir.Text);
        if (string.IsNullOrWhiteSpace(picked)) return;

        try
        {
            StatusChanged?.Invoke($"Loading {System.IO.Path.GetFileName(picked)} into native C# inference engine...");
            var loaded = await Task.Run(() => picked.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
                ? CleanRoomLlmModel.LoadFromGguf(picked)
                : CleanRoomLlmModel.LoadFromSafeTensors(picked));

            _activeModel = loaded;

            var dir = System.IO.Path.GetDirectoryName(picked) ?? ".";
            var tokCandidate = System.IO.Path.Combine(dir, "tokenizer.json");
            if (File.Exists(tokCandidate))
                _tokenizer = NativeBpeTokenizer.Load(tokCandidate);

            RefreshNativeChatModelLabel();
            TxtNativeChatTranscript.AppendText($"[Loaded] {loaded.Config.ModelName} ({LlmBlueprintCalculator.Calculate(loaded.Config).TotalParamsFormatted} params) natively in C#!\n\n");
            StatusChanged?.Invoke($"Loaded '{loaded.Config.ModelName}' for native C# inference.");
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Failed to load checkpoint into native C# engine:\n{ex.Message}", "Load Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void EditNativePrompt_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && !Keyboard.Modifiers.HasFlag(ModifierKeys.Shift))
        {
            e.Handled = true;
            BtnNativeSend_Click(sender, e);
        }
    }

    private async void BtnNativeSend_Click(object sender, RoutedEventArgs e)
    {
        if (_activeModel is null)
        {
            MessageBox.Show("Create or train a model first (or click 'Load Checkpoint...' to open a .gguf / .safetensors file).", "No Active Model", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var prompt = EditNativePrompt.Text?.Trim();
        if (string.IsNullOrWhiteSpace(prompt)) return;

        _tokenizer ??= NativeBpeTokenizer.CreateBaseByteTokenizer();
        var opts = new LlmGenerateOptions
        {
            Temperature = ParseFloat(EditGenTemp.Text, 0.75f),
            MaxNewTokens = Math.Clamp(ParseInt(EditGenMaxTokens.Text, 96), 4, 1024)
        };

        BtnNativeSend.IsEnabled = false;
        TxtNativeChatTranscript.AppendText($"You: {prompt}\nModel: ");
        TxtNativeChatTranscript.ScrollToEnd();
        StatusChanged?.Invoke("Generating response natively in C# (SIMD)...");

        try
        {
            await _activeModel.GenerateAsync(_tokenizer, prompt, opts, piece =>
            {
                Dispatcher.InvokeAsync(() =>
                {
                    TxtNativeChatTranscript.AppendText(piece);
                    TxtNativeChatTranscript.ScrollToEnd();
                });
            });
            TxtNativeChatTranscript.AppendText("\n\n");
            StatusChanged?.Invoke("Native C# generation complete.");
        }
        catch (Exception ex)
        {
            TxtNativeChatTranscript.AppendText($"\n[Error: {ex.Message}]\n\n");
        }
        finally
        {
            BtnNativeSend.IsEnabled = true;
        }
    }

    private void RefreshNativeChatModelLabel()
    {
        if (TxtNativeChatModel is null) return;
        if (_activeModel is not null)
        {
            var m = LlmBlueprintCalculator.Calculate(_activeModel.Config);
            TxtNativeChatModel.Text = $"Active Model: {_activeModel.Config.ModelName}  •  {m.TotalParamsFormatted} params  •  Vocab {_activeModel.Config.VocabSize:N0}  •  {_activeModel.Config.NumLayers}L / {_activeModel.Config.HiddenSize}H";
        }
        else if (_manifest is not null)
        {
            TxtNativeChatModel.Text = $"Project '{_manifest.Blueprint.ModelName}' ready — initialize or train weights in Steps 1-3.";
        }
    }

    private void EnsureProjectDirectory()
    {
        if (_manifest is not null) return;
        var dir = EditProjectDir.Text?.Trim();
        if (string.IsNullOrWhiteSpace(dir))
            dir = System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "ModelStudioProjects", "my-sovereign-llm");
        else
            dir = NetworkStoragePaths.ExpandAndResolvePath(dir);

        Directory.CreateDirectory(dir);
        var outDir = System.IO.Path.Combine(dir, "out");
        var shardsDir = System.IO.Path.Combine(dir, "shards");
        Directory.CreateDirectory(outDir);
        Directory.CreateDirectory(shardsDir);

        _manifest = new LlmProjectManifest
        {
            ProjectDirectory = dir,
            Blueprint = BuildBlueprintFromUi(),
            TokenizerPath = System.IO.Path.Combine(outDir, "tokenizer.json"),
            ShardsDirectory = shardsDir,
            OutputDirectory = outDir
        };
        _manifest.Save();
    }

    private ExportPrecision GetSelectedExportPrecision()
    {
        var tag = (ComboExportPrecision.SelectedItem as ComboBoxItem)?.Tag?.ToString() ?? "Q8_0";
        return Enum.TryParse<ExportPrecision>(tag, out var p) ? p : ExportPrecision.Q8_0;
    }

    private static int ParseInt(string? raw, int fallback) =>
        int.TryParse(raw?.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out var v) ? v : fallback;

    private static float ParseFloat(string? raw, float fallback) =>
        float.TryParse(raw?.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out var v) ? v : fallback;
}
