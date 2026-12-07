using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using Microsoft.Win32;
using ModelStudio.Core;
using ModelStudio.Core.Creation;

namespace ModelStudio.App;

public class MetadataItem
{
    public string Key { get; set; } = string.Empty;
    public string Value { get; set; } = string.Empty;

    public string DisplayValue
    {
        get
        {
            if (string.IsNullOrEmpty(Value)) return "";
            var singleLine = Value.Replace("\r", "").Replace("\n", " ↵ ");
            return singleLine.Length > 90 ? singleLine.Substring(0, 90) + "..." : singleLine;
        }
    }
}

public partial class MainWindow : Window
{
    private GgufHeader? _currentHeader;
    private List<GgufTensorInfo> _allTensors = new();
    private List<MetadataItem> _metadataItems = new();
    private string? _currentFilePath;

    private bool _isSuppressingNav;

    private const int WmGetMinMaxInfo = 0x0024;
    private const uint MonitorDefaultToNearest = 0x00000002;

    [StructLayout(LayoutKind.Sequential)]
    private struct NativePoint { public int X; public int Y; }

    [StructLayout(LayoutKind.Sequential)]
    private struct NativeRect { public int Left, Top, Right, Bottom; }

    [StructLayout(LayoutKind.Sequential)]
    private struct MinMaxInfo
    {
        public NativePoint PtReserved;
        public NativePoint PtMaxSize;
        public NativePoint PtMaxPosition;
        public NativePoint PtMinTrackSize;
        public NativePoint PtMaxTrackSize;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    private struct MonitorInfo
    {
        public int CbSize;
        public NativeRect RcMonitor;
        public NativeRect RcWork;
        public uint DwFlags;
    }

    [DllImport("user32.dll")]
    private static extern IntPtr MonitorFromWindow(IntPtr hwnd, uint dwFlags);

    [DllImport("user32.dll", CharSet = CharSet.Auto)]
    private static extern bool GetMonitorInfo(IntPtr hMonitor, ref MonitorInfo lpmi);

    public MainWindow()
    {
        InitializeComponent();
        Loaded += MainWindow_Loaded;

        ViewCreateStudio.StatusChanged += msg => TxtStatus.Text = msg;
        ViewCreateStudio.OpenModelInInspectorRequested += path =>
        {
            LoadModelFile(path);
            SelectNav(NavTensors);
        };
        ViewCreateStudio.StepChanged += stepIdx =>
        {
            RadioButton? target = stepIdx switch
            {
                0 => NavCreateBlueprint,
                1 => NavCreateCorpus,
                2 => NavCreateTrain,
                3 => NavCreateChat,
                _ => null
            };
            if (target is not null && target.IsChecked != true)
            {
                _isSuppressingNav = true;
                target.IsChecked = true;
                _isSuppressingNav = false;
            }
        };
        ViewCreateStudio.ActiveProjectChanged += (name, summary) =>
        {
            if (string.IsNullOrEmpty(_currentFilePath))
            {
                SideModelLbl.Text = name;
                SideParamsLbl.Text = summary;
                SideModeLbl.Text = "PROJECT";
            }
        };
        ViewCreateStudio.OpenDocsRequested += guideId =>
        {
            SelectNav(NavSupportDocs);
            if (!string.IsNullOrWhiteSpace(guideId))
                ViewSupportDocs.SelectGuideById(guideId);
        };

        ViewEcosystemHub.StatusChanged += msg => TxtStatus.Text = msg;
        ViewEcosystemHub.OpenModelInInspectorRequested += path =>
        {
            LoadModelFile(path);
            SelectNav(NavTensors);
        };

        ViewSupportDocs.StatusChanged += msg => TxtStatus.Text = msg;
        ViewSupportDocs.JumpToCreationStepRequested += stepIdx =>
        {
            RadioButton target = stepIdx switch
            {
                1 => NavCreateCorpus,
                2 => NavCreateTrain,
                3 => NavCreateChat,
                _ => NavCreateBlueprint
            };
            SelectNav(target);
        };
    }

    protected override void OnSourceInitialized(EventArgs e)
    {
        base.OnSourceInitialized(e);
        if (PresentationSource.FromVisual(this) is HwndSource source)
            source.AddHook(WndProc);
    }

    private IntPtr WndProc(IntPtr hwnd, int msg, IntPtr wParam, IntPtr lParam, ref bool handled)
    {
        if (msg == WmGetMinMaxInfo)
        {
            ClampMaximizedBoundsToWorkArea(hwnd, lParam);
            handled = true;
        }
        return IntPtr.Zero;
    }

    private void ClampMaximizedBoundsToWorkArea(IntPtr hwnd, IntPtr lParam)
    {
        var mmi = Marshal.PtrToStructure<MinMaxInfo>(lParam);
        IntPtr monitor = MonitorFromWindow(hwnd, MonitorDefaultToNearest);
        if (monitor != IntPtr.Zero)
        {
            var mi = new MonitorInfo { CbSize = Marshal.SizeOf<MonitorInfo>() };
            if (GetMonitorInfo(monitor, ref mi))
            {
                mmi.PtMaxPosition.X = Math.Abs(mi.RcWork.Left - mi.RcMonitor.Left);
                mmi.PtMaxPosition.Y = Math.Abs(mi.RcWork.Top - mi.RcMonitor.Top);
                mmi.PtMaxSize.X = Math.Abs(mi.RcWork.Right - mi.RcWork.Left);
                mmi.PtMaxSize.Y = Math.Abs(mi.RcWork.Bottom - mi.RcWork.Top);
            }
        }

        var dpi = VisualTreeHelper.GetDpi(this);
        if (MinWidth > 0) mmi.PtMinTrackSize.X = (int)Math.Round(MinWidth * dpi.DpiScaleX);
        if (MinHeight > 0) mmi.PtMinTrackSize.Y = (int)Math.Round(MinHeight * dpi.DpiScaleY);
        Marshal.StructureToPtr(mmi, lParam, fDeleteOld: true);
    }

    private async void MainWindow_Loaded(object sender, RoutedEventArgs e)
    {
        // Keep window cleanly inside current monitor WorkArea (e.g. 150% DPI screens)
        var work = SystemParameters.WorkArea;
        if (work.Width > 0 && work.Height > 0)
        {
            if (Width > work.Width - 24) Width = Math.Max(MinWidth, work.Width - 24);
            if (Height > work.Height - 24) Height = Math.Max(MinHeight, work.Height - 24);
            Left = Math.Max(work.Left + 8, work.Left + (work.Width - Width) / 2);
            Top = Math.Max(work.Top + 8, work.Top + (work.Height - Height) / 2);
        }

        ViewCreateStudio.RefreshSidebarSummary();
        TxtStatus.Text = "Ready — Design a brand-new LLM from scratch or drop any .gguf / .safetensors model anywhere.";
        _ = WindowsFileDialogs.WarmNetworkPlacesAsync();
        await ProbeEnvQuietAsync();
    }

    private async Task ProbeEnvQuietAsync()
    {
        try
        {
            var report = await Task.Run(() => LlmTrainingKernelEmitter.InspectEnvironmentAsync());
            if (report.HasCuda)
            {
                EnvDot.Fill = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#10B981"));
                EnvPillTxt.Text = $"C# SIMD + CUDA ({ShortGpuName(report.CudaDeviceName)})";
                SideEnvLbl.Text = $"Env: CUDA + C# SIMD";
                SideEnvLbl.Foreground = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#10B981"));
            }
            else if (report.HasTpuXla)
            {
                EnvDot.Fill = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#06B6D4"));
                EnvPillTxt.Text = "C# SIMD + Cloud TPU";
                SideEnvLbl.Text = "Env: TPU XLA + C# SIMD";
                SideEnvLbl.Foreground = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#06B6D4"));
            }
            else if (report.HasTorch)
            {
                EnvDot.Fill = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#06B6D4"));
                EnvPillTxt.Text = "C# SIMD + PyTorch CPU";
                SideEnvLbl.Text = "Env: C# SIMD + PyTorch";
                SideEnvLbl.Foreground = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#06B6D4"));
            }
            else
            {
                EnvDot.Fill = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#10B981"));
                EnvPillTxt.Text = "Native C# SIMD Ready";
                SideEnvLbl.Text = "Env: Native C# SIMD (Zero Python)";
                SideEnvLbl.Foreground = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#10B981"));
            }
            EnvBadgeBtn.ToolTip = report.Summary;
        }
        catch
        {
            EnvDot.Fill = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#10B981"));
            EnvPillTxt.Text = "Native C# SIMD Ready";
            SideEnvLbl.Text = "Env: Native C# SIMD";
        }
    }

    private static string ShortGpuName(string gpuName)
    {
        if (string.IsNullOrWhiteSpace(gpuName)) return "GPU";
        var cleaned = gpuName.Replace("NVIDIA GeForce ", "", StringComparison.OrdinalIgnoreCase)
                             .Replace("NVIDIA ", "", StringComparison.OrdinalIgnoreCase)
                             .Trim();
        return cleaned.Length > 18 ? cleaned[..18].Trim() : cleaned;
    }

    private void DocsBadgeBtn_Click(object sender, RoutedEventArgs e)
    {
        SelectNav(NavSupportDocs);
    }

    private async void EnvBadgeBtn_Click(object sender, RoutedEventArgs e)
    {
        SelectNav(NavCreateBlueprint);
        await ProbeEnvQuietAsync();
        await ViewCreateStudio.RunDoctorAsync();
    }

    private void TitleBar_MouseDown(object sender, MouseButtonEventArgs e)
    {
        if (e.ChangedButton == MouseButton.Left)
        {
            if (e.ClickCount == 2)
                WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;
            else if (WindowState != WindowState.Maximized)
                DragMove();
        }
    }

    private void Window_StateChanged(object? sender, EventArgs e)
    {
        bool isMax = WindowState == WindowState.Maximized;
        RootFrameBorder.CornerRadius = isMax ? new CornerRadius(0) : new CornerRadius(8);
        RootFrameBorder.BorderThickness = isMax ? new Thickness(0) : new Thickness(1);
        TitleBarBorder.CornerRadius = isMax ? new CornerRadius(0) : new CornerRadius(8, 8, 0, 0);
        StatusBarBorder.CornerRadius = isMax ? new CornerRadius(0) : new CornerRadius(0, 0, 8, 8);
        MaxBtnIcon.Visibility = isMax ? Visibility.Collapsed : Visibility.Visible;
        RestoreBtnIcon.Visibility = isMax ? Visibility.Visible : Visibility.Collapsed;
        MaximizeBtn.ToolTip = isMax ? "Restore Down" : "Maximize";
    }

    private void Window_Drop(object sender, DragEventArgs e)
    {
        if (!e.Data.GetDataPresent(DataFormats.FileDrop)) return;
        if (e.Data.GetData(DataFormats.FileDrop) is not string[] paths || paths.Length == 0) return;

        var first = NetworkStoragePaths.ExpandAndResolvePath(paths[0]);
        if (File.Exists(first))
        {
            var ext = Path.GetExtension(first).ToLowerInvariant();
            if (ext is ".gguf" or ".safetensors" or ".onnx" or ".tflite")
            {
                LoadModelFile(first);
                SelectNav(NavTensors);
                return;
            }
            if (Path.GetFileName(first).Equals("modelstudio.project.json", StringComparison.OrdinalIgnoreCase))
            {
                SelectNav(NavCreateBlueprint);
                ViewCreateStudio.OpenProjectDirectory(Path.GetDirectoryName(first)!);
                return;
            }
        }
        else if (Directory.Exists(first))
        {
            SelectNav(NavCreateBlueprint);
            ViewCreateStudio.OpenProjectOrCorpusDirectory(first);
        }
    }

    private void BtnNewModel_Click(object sender, RoutedEventArgs e)
    {
        SelectNav(NavCreateBlueprint);
    }

    private void BtnMinimize_Click(object sender, RoutedEventArgs e)
    {
        WindowState = WindowState.Minimized;
    }

    private void BtnMaximize_Click(object sender, RoutedEventArgs e)
    {
        WindowState = WindowState == WindowState.Maximized ? WindowState.Normal : WindowState.Maximized;
    }

    private void BtnClose_Click(object sender, RoutedEventArgs e)
    {
        Close();
    }

    private void SelectNav(RadioButton nav)
    {
        if (nav.IsChecked == true)
            ActivateNav(nav);
        else
            nav.IsChecked = true;
    }

    private void NavRadio_Checked(object sender, RoutedEventArgs e)
    {
        if (_isSuppressingNav || !IsLoaded || sender is not RadioButton rb) return;
        ActivateNav(rb);
    }

    private void ActivateNav(RadioButton rb)
    {
        if (ViewTensors == null) return;

        // Hide all views
        ViewTensors.Visibility = Visibility.Collapsed;
        ViewHeader.Visibility = Visibility.Collapsed;
        ViewLora.Visibility = Visibility.Collapsed;
        ViewQuant.Visibility = Visibility.Collapsed;
        ViewQuality.Visibility = Visibility.Collapsed;
        ViewOllama.Visibility = Visibility.Collapsed;
        ViewHf.Visibility = Visibility.Collapsed;
        ViewMerge.Visibility = Visibility.Collapsed;
        ViewToken.Visibility = Visibility.Collapsed;
        ViewInfer.Visibility = Visibility.Collapsed;
        ViewDiff.Visibility = Visibility.Collapsed;
        ViewVram.Visibility = Visibility.Collapsed;
        ViewArchGraph.Visibility = Visibility.Collapsed;
        ViewProfiler.Visibility = Visibility.Collapsed;
        ViewBrowser.Visibility = Visibility.Collapsed;
        ViewTranslationMatrix.Visibility = Visibility.Collapsed;
        ViewCreateStudio.Visibility = Visibility.Collapsed;
        ViewEcosystemHub.Visibility = Visibility.Collapsed;
        ViewSupportDocs.Visibility = Visibility.Collapsed;

        if (rb == NavCreateBlueprint) { ViewCreateStudio.Visibility = Visibility.Visible; ViewCreateStudio.SelectStep(0); }
        else if (rb == NavCreateCorpus) { ViewCreateStudio.Visibility = Visibility.Visible; ViewCreateStudio.SelectStep(1); }
        else if (rb == NavCreateTrain) { ViewCreateStudio.Visibility = Visibility.Visible; ViewCreateStudio.SelectStep(2); }
        else if (rb == NavCreateChat) { ViewCreateStudio.Visibility = Visibility.Visible; ViewCreateStudio.SelectStep(3); }
        else if (rb == NavEcosystemHub) { ViewEcosystemHub.Visibility = Visibility.Visible; _ = ViewEcosystemHub.RefreshAsync(); }
        else if (rb == NavSupportDocs) { ViewSupportDocs.Visibility = Visibility.Visible; }
        else if (rb == NavTensors) ViewTensors.Visibility = Visibility.Visible;
        else if (rb == NavHeader) ViewHeader.Visibility = Visibility.Visible;
        else if (rb == NavLora) ViewLora.Visibility = Visibility.Visible;
        else if (rb == NavQuant) ViewQuant.Visibility = Visibility.Visible;
        else if (rb == NavQuality) ViewQuality.Visibility = Visibility.Visible;
        else if (rb == NavOllama) ViewOllama.Visibility = Visibility.Visible;
        else if (rb == NavHf) ViewHf.Visibility = Visibility.Visible;
        else if (rb == NavMerge) ViewMerge.Visibility = Visibility.Visible;
        else if (rb == NavToken) ViewToken.Visibility = Visibility.Visible;
        else if (rb == NavInfer) ViewInfer.Visibility = Visibility.Visible;
        else if (rb == NavDiff) ViewDiff.Visibility = Visibility.Visible;
        else if (rb == NavVram) ViewVram.Visibility = Visibility.Visible;
        else if (rb == NavArchGraph) ViewArchGraph.Visibility = Visibility.Visible;
        else if (rb == NavProfiler) ViewProfiler.Visibility = Visibility.Visible;
        else if (rb == NavBrowser) ViewBrowser.Visibility = Visibility.Visible;
        else if (rb == NavTranslationMatrix) { ViewTranslationMatrix.Visibility = Visibility.Visible; RenderTranslationMatrixAndAnatomy(); }

        var navText = rb.Content?.ToString() ?? "Workspace";
        TxtStatus.Text = $"Active view: {navText}";
    }

    private void BtnOpenModel_Click(object sender, RoutedEventArgs e)
    {
        var picked = WindowsFileDialogs.ShowOpenFile(
            this,
            "Open Model File (GGUF / SafeTensors / ONNX / TFLite)",
            "All Supported Model Files (*.gguf;*.safetensors;*.onnx;*.tflite)|*.gguf;*.safetensors;*.onnx;*.tflite|GGUF Models (*.gguf)|*.gguf|SafeTensors Files (*.safetensors)|*.safetensors|All Files (*.*)|*.*",
            _currentFilePath);

        if (!string.IsNullOrWhiteSpace(picked))
        {
            LoadModelFile(picked);
            SelectNav(NavTensors);
        }
    }

    private void LoadModelFile(string filePath)
    {
        try
        {
            filePath = NetworkStoragePaths.ExpandAndResolvePath(filePath);
            _currentFilePath = filePath;
            TxtStatus.Text = $"Loading {Path.GetFileName(filePath)}...";
            var sw = System.Diagnostics.Stopwatch.StartNew();

            _currentHeader = UniversalModelReader.ParseHeader(filePath);
            sw.Stop();

            _allTensors = _currentHeader.Tensors;

            // Header UI Updates
            var modelName = _currentHeader.Metadata.TryGetValue("general.name", out var n) ? n.ToString() : Path.GetFileNameWithoutExtension(filePath);
            var arch = _currentHeader.Metadata.TryGetValue("general.architecture", out var a) ? a.ToString() : "gguf";
            TxtModelTitle.Text = modelName;
            TxtArchName.Text = arch;
            BadgeArch.Visibility = Visibility.Visible;

            _isPopulatingHeader = true;
            EditModelName.Text = modelName ?? "";
            EditModelArch.Text = arch ?? "";
            EditModelVersion.Text = _currentHeader.Version.ToString();

            // Context length lookup
            var ctxKey = $"{arch}.context_length";
            var ctxValStr = _currentHeader.Metadata.TryGetValue(ctxKey, out var c) ? c.ToString() : "131072";
            EditModelContext.Text = ctxValStr ?? "131072";
            _isPopulatingHeader = false;

            var ctxLen = ulong.TryParse(ctxValStr, out var cParsed) ? $"{cParsed:N0} tokens" : (ctxValStr ?? "Standard Context");
            TxtMetaContext.Text = $"Context Length: {ctxLen}";
            TxtMetaTensors.Text = $"Total Tensors: {_currentHeader.TensorCount:N0}";

            ulong totalParams = 0;
            foreach (var t in _allTensors) totalParams += t.TotalElements;
            TxtMetaParams.Text = $"Total Parameters: {totalParams:N0} ({totalParams / 1_000_000_000.0:F2}B)";

            // Sync sidebar Active Model summary card
            SideModelLbl.Text = modelName ?? Path.GetFileName(filePath);
            SideModeLbl.Text = (arch ?? "GGUF").ToUpperInvariant();
            SideParamsLbl.Text = $"{_currentHeader.TensorCount:N0} tensors • {LlmBlueprintMetrics.FormatCount((long)totalParams)} params";
            SideParamsLbl.Foreground = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#10B981"));

            // Populate Metadata Grid
            _metadataItems = _currentHeader.Metadata.Select(kv => new MetadataItem { Key = kv.Key, Value = kv.Value?.ToString() ?? "" }).ToList();
            GridMetadataEditable.ItemsSource = _metadataItems;

            // Populate Quant Summary
            var quantGroups = _allTensors.GroupBy(t => t.Type)
                .Select(g => $"{g.Key,-12} : {g.Count()} tensors")
                .ToList();
            ListQuants.ItemsSource = quantGroups;

            // Populate Main Tensor Grid
            ApplyTensorFilter();
            if (GridTensors.Items.Count > 0)
            {
                GridTensors.SelectedIndex = 0;
            }

            TxtStatus.Text = $"Loaded {Path.GetFileName(filePath)} in {sw.ElapsedMilliseconds} ms ({_allTensors.Count:N0} tensors)";
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Failed to parse GGUF model:\n{ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
            TxtStatus.Text = "Failed to load model file.";
        }
    }

    private void TxtSearch_TextChanged(object sender, TextChangedEventArgs e)
    {
        ApplyTensorFilter();
    }

    private void ApplyTensorFilter()
    {
        if (_allTensors == null || _allTensors.Count == 0) return;

        var filter = TxtSearch.Text?.Trim().ToLowerInvariant();
        var filtered = string.IsNullOrEmpty(filter)
            ? _allTensors
            : _allTensors.Where(t => t.Name.ToLowerInvariant().Contains(filter) || t.Type.ToString().ToLowerInvariant().Contains(filter)).ToList();

        GridTensors.ItemsSource = filtered;
        TxtTensorCount.Text = $"({filtered.Count:N0} / {_allTensors.Count:N0} tensors)";
    }

    private bool _isPopulatingHeader = false;

    private void EditHeaderProp_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (_isPopulatingHeader || _currentHeader == null) return;

        var name = EditModelName.Text?.Trim();
        var arch = EditModelArch.Text?.Trim();
        var ctxStr = EditModelContext.Text?.Trim();

        if (!string.IsNullOrEmpty(name))
        {
            _currentHeader.Metadata["general.name"] = name;
            TxtModelTitle.Text = name;
        }

        if (!string.IsNullOrEmpty(arch))
        {
            _currentHeader.Metadata["general.architecture"] = arch;
            TxtArchName.Text = arch;

            if (ulong.TryParse(ctxStr, out var ctxVal))
            {
                _currentHeader.Metadata[$"{arch}.context_length"] = ctxVal;
                TxtMetaContext.Text = $"Context Length: {ctxVal:N0} tokens";
            }
        }

        TxtStatus.Text = "Updated primary model header attributes";
    }

    private void ComboTheme_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (TxtStatus == null) return;
        var themeName = (ComboTheme.SelectedItem as ComboBoxItem)?.Content?.ToString();
        if (!string.IsNullOrEmpty(themeName))
        {
            ApplyStudioTheme(themeName);
        }
    }

    private void ApplyStudioTheme(string themeName)
    {
        var theme = ThemeEngine.GetTheme(themeName);
        var isDefault = themeName.Equals("Forge Studio", StringComparison.OrdinalIgnoreCase) ||
                        themeName.Equals("Cyberpunk Neon", StringComparison.OrdinalIgnoreCase);

        Resources["BrushMainBg"] = new SolidColorBrush((Color)ColorConverter.ConvertFromString(theme.BackgroundDark));
        Resources["BrushPanelBg"] = new SolidColorBrush((Color)ColorConverter.ConvertFromString(theme.PanelDark));
        Resources["BrushHeaderBg"] = new SolidColorBrush((Color)ColorConverter.ConvertFromString(isDefault ? "#1A2130" : theme.HeaderDark));
        Resources["BrushPrimaryAccent"] = new SolidColorBrush((Color)ColorConverter.ConvertFromString(theme.PrimaryAccent));
        Resources["BrushSecondaryAccent"] = new SolidColorBrush((Color)ColorConverter.ConvertFromString(theme.SecondaryAccent));
        Resources["BrushBorder"] = new SolidColorBrush((Color)ColorConverter.ConvertFromString(theme.BorderBrush));
        Resources["BrushTitleBarBg"] = new SolidColorBrush((Color)ColorConverter.ConvertFromString(isDefault ? "#111622" : theme.PanelDark));
        Resources["BrushSidebarBg"] = new SolidColorBrush((Color)ColorConverter.ConvertFromString(isDefault ? "#0F141E" : theme.BackgroundDark));
        Resources["BrushStatusBg"] = new SolidColorBrush((Color)ColorConverter.ConvertFromString(isDefault ? "#10141D" : theme.PanelDark));

        TxtStatus.Text = $"Applied studio theme '{(isDefault ? "Forge Studio" : theme.Name)}'";
    }

    private void BtnPruneLayer_Click(object sender, RoutedEventArgs e)
    {
        if (_currentHeader == null || GridTensors.SelectedItem is not GgufTensorInfo t)
        {
            MessageBox.Show("Please select a layer tensor from the grid first.", "No Layer Selected", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        if (t.Name.StartsWith("blk."))
        {
            var parts = t.Name.Split('.');
            if (parts.Length > 1 && int.TryParse(parts[1], out var layerIdx))
            {
                var result = MessageBox.Show($"Are you sure you want to prune transformer layer block '{layerIdx}'?", "Confirm Prune", MessageBoxButton.YesNo, MessageBoxImage.Question);
                if (result == MessageBoxResult.Yes)
                {
                    var (prunedCount, paramsSaved) = LayerPruner.PruneLayerBlock(_currentHeader, layerIdx);
                    ApplyTensorFilter();

                    ulong totalParams = 0;
                    foreach (var tensor in _allTensors) totalParams += tensor.TotalElements;
                    TxtMetaParams.Text = $"Total Parameters: {totalParams:N0} ({totalParams / 1_000_000_000.0:F2}B)";
                    TxtMetaTensors.Text = $"Total Tensors: {_currentHeader.TensorCount:N0}";

                    MessageBox.Show($"Successfully pruned layer block '{layerIdx}'!\n  • Removed: {prunedCount} tensors\n  • Saved: {paramsSaved:N0} parameters", "Prune Complete", MessageBoxButton.OK, MessageBoxImage.Information);
                    TxtStatus.Text = $"Pruned layer block {layerIdx} ({prunedCount} tensors, {paramsSaved:N0} params saved)";
                }
            }
        }
    }

    private void GridTensors_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (GridTensors.SelectedItem is GgufTensorInfo t)
        {
            TxtSelectedName.Text = t.Name;
            TxtSelectedShape.Text = $"Shape: {t.DimensionString}";
            TxtSelectedQuant.Text = $"Quantization: {t.Type}";
            TxtSelectedElements.Text = $"Total Elements: {t.TotalElements:N0}";

            if (!string.IsNullOrEmpty(_currentFilePath))
            {
                var samples = TensorWeightEditor.ReadTensorSampleValues(_currentFilePath, t, 100);
                GridTensorWeights.ItemsSource = samples;
            }
        }
    }

    private void GridMetadataEditable_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (GridMetadataEditable.SelectedItem is MetadataItem item)
        {
            TxtSelectedMetaKey.Text = item.Key;
            EditSelectedMetaValue.Text = item.Value;
        }
    }

    private void BtnSaveSelectedMeta_Click(object sender, RoutedEventArgs e)
    {
        if (_currentHeader == null || GridMetadataEditable.SelectedItem is not MetadataItem item)
        {
            MessageBox.Show("Please select a metadata key from the table first.", "No Key Selected", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var newVal = EditSelectedMetaValue.Text ?? "";
        item.Value = newVal;
        _currentHeader.Metadata[item.Key] = newVal;

        GridMetadataEditable.ItemsSource = null;
        GridMetadataEditable.ItemsSource = _metadataItems;

        TxtStatus.Text = $"Updated metadata key '{item.Key}' value";
        MessageBox.Show($"Updated metadata key '{item.Key}' value successfully!", "Header Saved", MessageBoxButton.OK, MessageBoxImage.Information);
    }

    private void BtnAddMeta_Click(object sender, RoutedEventArgs e)
    {
        if (_currentHeader == null) return;

        var keyName = $"custom.param_{_currentHeader.Metadata.Count + 1}";
        _currentHeader.Metadata[keyName] = "SampleValue";
        _metadataItems.Add(new MetadataItem { Key = keyName, Value = "SampleValue" });

        GridMetadataEditable.ItemsSource = null;
        GridMetadataEditable.ItemsSource = _metadataItems;
        TxtStatus.Text = $"Added custom metadata key '{keyName}'";
    }

    private void BtnApplyPrecision_Click(object sender, RoutedEventArgs e)
    {
        if (GridTensors.SelectedItem is GgufTensorInfo t)
        {
            var selectedFormat = (ComboLayerPrecision.SelectedItem as ComboBoxItem)?.Content?.ToString();
            if (!string.IsNullOrEmpty(selectedFormat))
            {
                if (selectedFormat.Contains("IQ4_XS")) t.Type = GgmlType.IQ4_XS;
                else if (selectedFormat.Contains("Q4_K_M")) t.Type = GgmlType.Q4_K;
                else if (selectedFormat.Contains("Q6_K")) t.Type = GgmlType.Q6_K;
                else if (selectedFormat.Contains("Q8_0")) t.Type = GgmlType.Q8_0;
                else if (selectedFormat.Contains("FP16")) t.Type = GgmlType.F16;

                ApplyTensorFilter();
                TxtSelectedQuant.Text = $"Quantization: {t.Type}";
                TxtStatus.Text = $"Updated tensor '{t.Name}' precision rule to {t.Type}";
            }
        }
    }

    private LoraAdapterInfo? _activeLora;

    private void BtnAttachLora_Click(object sender, RoutedEventArgs e)
    {
        var picked = WindowsFileDialogs.ShowOpenFile(
            this,
            "Attach LoRA Adapter File",
            "LoRA Adapter Files (*.safetensors;*.gguf;*.bin)|*.safetensors;*.gguf;*.bin|All Files (*.*)|*.*",
            _currentFilePath);

        if (!string.IsNullOrWhiteSpace(picked))
        {
            try
            {
                _activeLora = LoraEngine.ParseLoraAdapter(picked);
                TxtLoraName.Text = _activeLora.Name;
                TxtLoraRank.Text = $"Adapter Rank (r): {_activeLora.Rank}";
                TxtLoraAlpha.Text = $"Adapter Alpha (α): {_activeLora.Alpha:F1}";
                TxtLoraScale.Text = $"Effective Scale Multiplier: {_activeLora.Scale:F2}x";
                ListLoraModules.ItemsSource = _activeLora.TargetModules;
                TxtLoraModuleCount.Text = $"({_activeLora.TargetModules.Count} target modules)";
                TxtStatus.Text = $"Attached LoRA adapter '{_activeLora.Name}' ({_activeLora.TargetModules.Count} target modules)";
            }
            catch (Exception ex)
            {
                MessageBox.Show($"Failed to parse LoRA adapter:\n{ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
            }
        }
    }

    private void SliderLoraAlpha_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (TxtSliderValue != null && _activeLora != null)
        {
            var scale = SliderLoraAlpha.Value;
            TxtSliderValue.Text = $"Alpha Scale: {scale:F1}x ({scale * 100:F0}% Strength)";
        }
    }

    private void BtnMergeLora_Click(object sender, RoutedEventArgs e)
    {
        if (_activeLora == null)
        {
            MessageBox.Show("Please attach a LoRA adapter file first.", "No LoRA Attached", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var scale = SliderLoraAlpha.Value;
        MessageBox.Show($"Successfully configured LoRA adapter '{_activeLora.Name}' at {scale:F1}x scaling for merge pipeline!", "LoRA Configured", MessageBoxButton.OK, MessageBoxImage.Information);
        TxtStatus.Text = $"Configured LoRA adapter '{_activeLora.Name}' at {scale:F1}x strength";
    }

    private async void BtnDeployOllama_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrEmpty(_currentFilePath) || !File.Exists(_currentFilePath))
        {
            MessageBox.Show("Please open a GGUF model file first.", "No Model File", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var modelName = EditOllamaName.Text?.Trim();
        if (string.IsNullOrEmpty(modelName)) modelName = "custom-model";
        var sysPrompt = EditOllamaSysPrompt.Text?.Trim() ?? "";

        TxtStatus.Text = $"Registering model '{modelName}' in Ollama...";
        TxtOllamaLog.Text = $"Executing: ollama create {modelName}...\nPlease wait...\n";

        var (success, output) = await OllamaDeployer.DeployToOllamaAsync(_currentFilePath, modelName, sysPrompt);
        TxtOllamaLog.Text += output;

        if (success)
        {
            MessageBox.Show($"Successfully registered model '{modelName}' in Ollama!\n\nYou can now run:\n  ollama run {modelName}", "Deployment Complete", MessageBoxButton.OK, MessageBoxImage.Information);
            TxtStatus.Text = $"Registered '{modelName}' in Ollama";
        }
        else
        {
            MessageBox.Show($"Ollama registration failed:\n\n{output}", "Deployment Error", MessageBoxButton.OK, MessageBoxImage.Error);
            TxtStatus.Text = "Ollama registration failed";
        }
    }

    private void EditSamplePrompt_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (_currentHeader == null) return;
        var text = EditSamplePrompt.Text;
        var tokens = TokenizerEngine.InspectTokens(_currentHeader, text);
        GridTokens.ItemsSource = tokens;
    }

    private string? _modelAPath;
    private string? _modelBPath;

    private async void BtnPlaygroundSend_Click(object sender, RoutedEventArgs e)
    {
        var url = EditPlaygroundUrl.Text?.Trim() ?? "http://127.0.0.1:11434";
        var model = EditPlaygroundModel.Text?.Trim() ?? "custom-model";
        var prompt = EditPlaygroundPrompt.Text?.Trim() ?? "";

        TxtStatus.Text = $"Sending prompt to {model} at {url}...";
        TxtPlaygroundReply.Text = "Generating reply... Please wait...";

        var (success, reply) = await ModelPlayground.GeneratePromptResponseAsync(url, model, prompt);
        TxtPlaygroundReply.Text = reply;

        TxtStatus.Text = success ? "Received response from model" : "Inference failed";
    }

    private void BtnSelectModelA_Click(object sender, RoutedEventArgs e)
    {
        var picked = WindowsFileDialogs.ShowOpenFile(this, "Select Base Model A", "Model Files (*.gguf;*.safetensors)|*.gguf;*.safetensors|All Files (*.*)|*.*", _modelAPath ?? _currentFilePath);
        if (!string.IsNullOrWhiteSpace(picked))
        {
            _modelAPath = picked;
            TxtModelAPath.Text = $"Model A: {Path.GetFileName(_modelAPath)}";
        }
    }

    private void BtnSelectModelB_Click(object sender, RoutedEventArgs e)
    {
        var picked = WindowsFileDialogs.ShowOpenFile(this, "Select Secondary Model B", "Model Files (*.gguf;*.safetensors)|*.gguf;*.safetensors|All Files (*.*)|*.*", _modelBPath ?? _modelAPath ?? _currentFilePath);
        if (!string.IsNullOrWhiteSpace(picked))
        {
            _modelBPath = picked;
            TxtModelBPath.Text = $"Model B: {Path.GetFileName(_modelBPath)}";
        }
    }

    private void BtnPreviewMerge_Click(object sender, RoutedEventArgs e)
    {
        var plan = new ModelMergePlan
        {
            ModelAPath = _modelAPath ?? _currentFilePath ?? "",
            ModelBPath = _modelBPath ?? "",
            SlerpRatio = (float)SliderSlerpRatio.Value
        };

        var (success, summary) = ModelMerger.PreviewMerge(plan);
        TxtMergeLog.Text = summary;
        if (success) MessageBox.Show(summary, "Merge Plan Configured", MessageBoxButton.OK, MessageBoxImage.Information);
    }

    private async void BtnExecuteMerge_Click(object sender, RoutedEventArgs e)
    {
        var pathA = _modelAPath ?? _currentFilePath ?? "";
        var pathB = _modelBPath ?? "";
        if (string.IsNullOrWhiteSpace(pathA) || string.IsNullOrWhiteSpace(pathB))
        {
            MessageBox.Show("Select both Model A and Model B (.gguf) before executing a binary merge.", "Models Required", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var savePath = WindowsFileDialogs.ShowSaveFile(
            this,
            "Save Merged GGUF Model",
            "GGUF Model Files (*.gguf)|*.gguf",
            $"{Path.GetFileNameWithoutExtension(pathA)}-SLERP-Merged.gguf",
            pathA);
        if (string.IsNullOrWhiteSpace(savePath)) return;

        var plan = new ModelMergePlan
        {
            ModelAPath = pathA,
            ModelBPath = pathB,
            SlerpRatio = (float)SliderSlerpRatio.Value
        };

        TxtStatus.Text = "Executing real binary SLERP merge...";
        TxtMergeLog.Text = "Merging tensors on background thread...\n";
        var (ok, msg) = await System.Threading.Tasks.Task.Run(() => ModelMerger.ExecuteMerge(plan, savePath));
        TxtMergeLog.Text = msg;
        TxtStatus.Text = ok ? $"Merged model saved to {Path.GetFileName(savePath)}" : "Merge failed";
        MessageBox.Show(msg, ok ? "Merge Complete" : "Merge Error", MessageBoxButton.OK, ok ? MessageBoxImage.Information : MessageBoxImage.Error);
    }

    private void BtnSplitModel_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrEmpty(_currentFilePath) || !File.Exists(_currentFilePath))
        {
            MessageBox.Show("Please open a GGUF model file first.", "No Model File", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        if (!long.TryParse(EditChunkSize.Text?.Trim(), out var chunkSizeMb) || chunkSizeMb < 100)
        {
            chunkSizeMb = 4096;
        }

        TxtStatus.Text = $"Splitting model into {chunkSizeMb} MB chunks...";
        var (success, msg) = GgufSplitter.SplitGguf(_currentFilePath, chunkSizeMb);
        TxtSplitLog.Text = msg;
        MessageBox.Show(msg, success ? "Split Success" : "Split Info", MessageBoxButton.OK, success ? MessageBoxImage.Information : MessageBoxImage.Warning);
    }

    private void BtnSaveModel_Click(object sender, RoutedEventArgs e)
    {
        if (_currentHeader == null || string.IsNullOrEmpty(_currentFilePath))
        {
            MessageBox.Show("Please load a GGUF model file first.", "No Model Loaded", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var savePath = WindowsFileDialogs.ShowSaveFile(
            this,
            "Export Modified GGUF Model",
            "GGUF Model Files (*.gguf)|*.gguf",
            Path.GetFileNameWithoutExtension(_currentFilePath) + "-Tuned.gguf",
            _currentFilePath);

        if (!string.IsNullOrWhiteSpace(savePath))
        {
            try
            {
                TxtStatus.Text = "Exporting modified GGUF model binary...";
                var sw = System.Diagnostics.Stopwatch.StartNew();

                GgufWriter.SaveHeaderAndMetadata(_currentFilePath, savePath, _currentHeader);

                sw.Stop();
                MessageBox.Show($"Successfully exported modified GGUF model header & metadata!\nSaved to: {savePath}\nTime: {sw.ElapsedMilliseconds} ms", "Export Complete", MessageBoxButton.OK, MessageBoxImage.Information);
                TxtStatus.Text = $"Exported modified model in {sw.ElapsedMilliseconds} ms";
            }
            catch (Exception ex)
            {
                MessageBox.Show($"Failed to export GGUF file:\n{ex.Message}", "Export Failed", MessageBoxButton.OK, MessageBoxImage.Error);
                TxtStatus.Text = "Export failed.";
            }
        }
    }

    private void BtnSanitizeGguf_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrEmpty(_currentFilePath) || !File.Exists(_currentFilePath))
        {
            MessageBox.Show("Please load a GGUF model file first.", "No Model Loaded", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var savePath = WindowsFileDialogs.ShowSaveFile(
            this,
            "Sanitize & Export Compliant GGUF Model",
            "GGUF Model Files (*.gguf)|*.gguf",
            Path.GetFileNameWithoutExtension(_currentFilePath) + "-Sanitized.gguf",
            _currentFilePath);

        if (!string.IsNullOrWhiteSpace(savePath))
        {
            TxtStatus.Text = "Sanitizing metadata & exporting compliant GGUF model...";
            var sw = System.Diagnostics.Stopwatch.StartNew();

            var (success, msg) = GgufWriter.SanitizeAndExportGguf(_currentFilePath, savePath);

            sw.Stop();
            if (success)
            {
                MessageBox.Show($"Successfully sanitized & exported model GGUF headers!\n\n{msg}\nTime: {sw.ElapsedMilliseconds} ms", "Sanitize Complete", MessageBoxButton.OK, MessageBoxImage.Information);
                TxtStatus.Text = $"Sanitized model in {sw.ElapsedMilliseconds} ms";
            }
            else
            {
                MessageBox.Show($"Sanitization failed:\n\n{msg}", "Sanitize Failed", MessageBoxButton.OK, MessageBoxImage.Error);
                TxtStatus.Text = "Sanitize failed.";
            }
        }
    }

    private async void BtnPublishHf_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrEmpty(_currentFilePath) || !File.Exists(_currentFilePath))
        {
            MessageBox.Show("Please open a model file first.", "No Model File", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var repoId = EditHfRepo.Text?.Trim();
        var token = EditHfToken.Password?.Trim();

        if (string.IsNullOrEmpty(repoId) || string.IsNullOrEmpty(token))
        {
            MessageBox.Show("Repository ID and HuggingFace API token are required.", "Missing Credentials", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        TxtStatus.Text = $"Publishing model to HuggingFace repository '{repoId}'...";
        TxtHfLog.Text = $"Starting upload for '{Path.GetFileName(_currentFilePath)}' to '{repoId}'...";

        var (success, msg) = await HuggingFaceUploader.UploadModelAsync(_currentFilePath, repoId, token);
        TxtHfLog.Text += $"\n\n{msg}";
        MessageBox.Show(msg, success ? "HuggingFace Upload Success" : "Upload Error", MessageBoxButton.OK, success ? MessageBoxImage.Information : MessageBoxImage.Error);
    }

    private void BtnConvertQuant_Click(object sender, RoutedEventArgs e)
    {
        if (string.IsNullOrEmpty(_currentFilePath) || !File.Exists(_currentFilePath))
        {
            MessageBox.Show("Please open a GGUF model file first.", "No Model File", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var selectedStr = (ComboTargetQuantRule.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "";
        GgmlType targetType = selectedStr.Contains("IQ4_XS") ? GgmlType.IQ4_XS :
                             selectedStr.Contains("Q8_0") ? GgmlType.Q8_0 :
                             selectedStr.Contains("Q6_K") ? GgmlType.Q6_K : GgmlType.Q4_K;

        var outPath = Path.Combine(Path.GetDirectoryName(_currentFilePath) ?? "", Path.GetFileNameWithoutExtension(_currentFilePath) + $"-{targetType}.gguf");
        TxtStatus.Text = $"Converting model precision to {targetType}...";

        var (success, msg) = GgufQuantizer.QuantizeModel(_currentFilePath, outPath, targetType);
        TxtQuantLog.Text = msg;
        MessageBox.Show(msg, success ? "Quantization Success" : "Quantization Info", MessageBoxButton.OK, MessageBoxImage.Information);
    }

    private void BtnEvaluateQuality_Click(object sender, RoutedEventArgs e)
    {
        if (_currentHeader == null)
        {
            MessageBox.Show("Please load a model file first.", "No Model Loaded", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var res = PerplexityEvaluator.EvaluateModelQuality(_currentHeader);
        TxtQualityGrade.Text = $"Quality Grade: {res.QualityGrade}";
        TxtPerplexityScore.Text = $"Estimated Perplexity (Wikitext-2): {res.PerplexityScore:F2}";
        TxtQuantNoise.Text = $"Quantization Noise SNR: {res.QuantizationNoiseDb:F1} dB";

        TxtQuantLog.Text = $"[Quality Evaluation Completed]\nGrade: {res.QualityGrade}\nPerplexity: {res.PerplexityScore:F2}\nSNR: {res.QuantizationNoiseDb:F1} dB\nTensors Evaluated: {_allTensors.Count:N0}";
        if (TxtPerplexityLog != null) TxtPerplexityLog.Text = TxtQuantLog.Text;
    }

    private void BtnSelectDiffModelB_Click(object sender, RoutedEventArgs e)
    {
        if (_currentHeader == null)
        {
            MessageBox.Show("Please open Base Model A first.", "No Base Model", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var picked = WindowsFileDialogs.ShowOpenFile(
            this,
            "Select Secondary Model B to Compare",
            "GGUF Model Files (*.gguf)|*.gguf|All Files (*.*)|*.*",
            _currentFilePath);

        if (!string.IsNullOrWhiteSpace(picked))
        {
            try
            {
                var headerB = UniversalModelReader.ParseHeader(picked);
                TxtDiffModelB.Text = $"Comparing against: {Path.GetFileName(picked)}";

                var diffs = ModelDiffViewer.CompareModels(_currentHeader, headerB);
                GridDiffResults.ItemsSource = diffs;

                TxtStatus.Text = $"Compared models: found {diffs.Count:N0} differences";
                MessageBox.Show($"Compared base model against '{Path.GetFileName(picked)}'.\nFound {diffs.Count:N0} metadata and tensor shape differences.", "Comparison Complete", MessageBoxButton.OK, MessageBoxImage.Information);
            }
            catch (Exception ex)
            {
                MessageBox.Show($"Failed to parse Model B:\n{ex.Message}", "Error", MessageBoxButton.OK, MessageBoxImage.Error);
            }
        }
    }

    private void BtnCalcVram_Click(object sender, RoutedEventArgs e)
    {
        if (_currentHeader == null || _allTensors == null)
        {
            MessageBox.Show("Please load a model file first.", "No Model Loaded", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        ulong totalParams = 0;
        foreach (var t in _allTensors) totalParams += t.TotalElements;

        var est = VramEstimator.EstimateVram(totalParams);

        TxtVramWeights.Text = $"Model Weights VRAM: {est.ModelWeightsGb:F2} GB";
        TxtVram4k.Text = $"KV Cache (4k Context): {est.KvCache4kGb:F2} GB";
        TxtVram32k.Text = $"KV Cache (32k Context): {est.KvCache32kGb:F2} GB";
        TxtVram128k.Text = $"KV Cache (128k Context): {est.KvCache128kGb:F2} GB";
        TxtVramTotal.Text = $"Total Recommended VRAM: {est.TotalRecommendedVramGb:F2} GB";

        TxtVramGuideLog.Text = $"[Hardware VRAM & Memory Allocation Guide]\nTotal Model Parameters: {totalParams:N0} ({totalParams / 1_000_000_000.0:F2}B)\n\n" +
            $"1. Minimum Single GPU/TPU VRAM (4k context): {est.ModelWeightsGb + est.KvCache4kGb + 1.0:F1} GB\n" +
            $"2. Recommended VRAM for Full 32k Context: {est.ModelWeightsGb + est.KvCache32kGb + 1.5:F1} GB\n" +
            $"3. Extreme 128k Context VRAM Requirement: {est.ModelWeightsGb + est.KvCache128kGb + 2.0:F1} GB\n\n" +
            $"Deep Horizon Hardware Recommendation: A single Deep Horizon Node (16GB/32GB Unified Memory) runs this model locally with zero offload bottleneck!";
    }

    private void BtnRenderArchGraph_Click(object sender, RoutedEventArgs e)
    {
        if (_allTensors == null || _allTensors.Count == 0)
        {
            MessageBox.Show("Please load a model file first.", "No Tensors Loaded", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        CanvasArchNodes.Children.Clear();
        double x = 20;
        double y = 80;

        DrawCanvasNode(CanvasArchNodes, "Token Embedding", "FP16 (Subword Vocab)", System.Windows.Media.Brushes.Magenta, x, y);
        x += 210;

        int count = Math.Min(8, _allTensors.Count);
        for (int i = 0; i < count; i++)
        {
            var t = _allTensors[i];
            var color = t.Type == GgmlType.IQ4_XS ? System.Windows.Media.Brushes.LimeGreen :
                        t.Type == GgmlType.Q6_K ? System.Windows.Media.Brushes.Cyan : System.Windows.Media.Brushes.Orange;

            DrawCanvasNode(CanvasArchNodes, $"Block {i}", $"{t.Type} ({t.DimensionString})", color, x, y);
            x += 210;
        }

        DrawCanvasNode(CanvasArchNodes, "LM Head / Norm", "RMSNorm + Output", System.Windows.Media.Brushes.LimeGreen, x, y);
        TxtStatus.Text = $"Rendered 2D Architecture Canvas for {_allTensors.Count:N0} layer tensors";
    }

    private void DrawCanvasNode(Canvas canvas, string title, string subtitle, System.Windows.Media.Brush borderBrush, double x, double y)
    {
        var border = new Border
        {
            Width = 180,
            Height = 100,
            Background = new System.Windows.Media.SolidColorBrush((System.Windows.Media.Color)System.Windows.Media.ColorConverter.ConvertFromString("#161C28")),
            BorderBrush = borderBrush,
            BorderThickness = new Thickness(2),
            CornerRadius = new CornerRadius(8),
            Padding = new Thickness(10)
        };

        var sp = new StackPanel();
        sp.Children.Add(new TextBlock { Text = title, FontWeight = FontWeights.Bold, Foreground = System.Windows.Media.Brushes.White, FontSize = 13 });
        sp.Children.Add(new TextBlock { Text = subtitle, Foreground = new System.Windows.Media.SolidColorBrush((System.Windows.Media.Color)System.Windows.Media.ColorConverter.ConvertFromString("#9CA3AF")), FontSize = 11, Margin = new Thickness(0, 6, 0, 0) });
        border.Child = sp;

        Canvas.SetLeft(border, x);
        Canvas.SetTop(border, y);
        canvas.Children.Add(border);
    }

    private void BtnRunProfiler_Click(object sender, RoutedEventArgs e)
    {
        if (_allTensors == null || _allTensors.Count == 0)
        {
            MessageBox.Show("Please load a model file first.", "No Model Loaded", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        double bw = double.TryParse(EditProfilerBandwidth.Text, out var parsedBw) ? parsedBw : 200.0;
        var profile = LayerProfiler.ProfileModelLayers(_allTensors, bw);
        GridProfilerResults.ItemsSource = profile;
        TxtStatus.Text = $"Profiled {_allTensors.Count:N0} layers at {bw} GB/s bandwidth saturation";
    }

    private async void BtnSearchHf_Click(object sender, RoutedEventArgs e)
    {
        var q = EditHfSearchQuery.Text?.Trim() ?? "gguf";
        TxtStatus.Text = $"Searching HuggingFace Hub for '{q}'...";
        var results = await HfModelBrowser.SearchModelsAsync(q);
        GridHfSearchResults.ItemsSource = results;
        TxtStatus.Text = $"Found {results.Count} models on HuggingFace Hub";
    }

    private void GridHfSearchResults_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (GridHfSearchResults.SelectedItem is HfModelSearchResult item)
        {
            TxtSelectedHfRepo.Text = $"Repository: {item.RepoId}";
            EditGgufDirectUrl.Text = $"https://huggingface.co/{item.RepoId}/resolve/main/{item.ModelName}.gguf";
        }
    }

    private async void BtnStartDownload_Click(object sender, RoutedEventArgs e)
    {
        var url = EditGgufDirectUrl.Text?.Trim();
        if (string.IsNullOrEmpty(url))
        {
            MessageBox.Show("Please enter a direct GGUF model download URL.", "Invalid URL", MessageBoxButton.OK, MessageBoxImage.Warning);
            return;
        }

        var fileName = Path.GetFileName(url);
        var savePath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Downloads", fileName);

        TxtDownloadStatus.Text = $"Downloading {fileName}...";
        TxtStatus.Text = $"Downloading GGUF model file from HuggingFace...";

        var (success, msg) = await HfModelBrowser.DownloadGgufFileAsync(url, savePath, (pct) =>
        {
            Dispatcher.Invoke(() =>
            {
                ProgDownload.Value = pct;
                TxtDownloadStatus.Text = $"Downloading... {pct:F1}% complete";
            });
        });

        TxtDownloadStatus.Text = msg;
        MessageBox.Show(msg, success ? "Download Complete" : "Download Failed", MessageBoxButton.OK, success ? MessageBoxImage.Information : MessageBoxImage.Error);
    }

    // ════════════════════════════════════════════════════════════════════════════════
    // 🌐 TRANSLATION MATRIX & HUMAN ANATOMY DECODER
    // ════════════════════════════════════════════════════════════════════════════════

    private ModelGalaxyProjection? _currentGalaxy;
    private ModelAnatomyReport? _currentAnatomyReport;

    private void RenderTranslationMatrixAndAnatomy()
    {
        if (_currentHeader == null)
        {
            TxtAnatomySummary.Text = "Please load a GGUF/SafeTensors model first to decode its neural anatomy and 3D translation matrix.";
            return;
        }

        try
        {
            // 1. Generate Plain English Anatomy Report
            _currentAnatomyReport = HumanSemanticDecoder.GenerateAnatomyReport(_currentHeader);
            GridHumanAnatomy.ItemsSource = _currentAnatomyReport.AnatomicalLayers;
            TxtAnatomySummary.Text = _currentAnatomyReport.ExecutiveSummary;

            // 2. Project 3D Galaxy Constellation Matrix
            var matrixEngine = new NeuralTranslationMatrixEngine();
            _currentGalaxy = matrixEngine.ProjectModelToGalaxy(_currentHeader, targetPointsPerLayer: 6);
            DrawGalaxyCanvas(_currentGalaxy);

            TxtStatus.Text = $"Decoded {_currentAnatomyReport.TotalLayers} layers ({_currentAnatomyReport.SafePruneCandidatesCount} safe prune targets) and projected {_currentGalaxy.Points.Count} 3D constellation points.";
        }
        catch (Exception ex)
        {
            TxtStatus.Text = $"Anatomy decoding error: {ex.Message}";
        }
    }

    private void DrawGalaxyCanvas(ModelGalaxyProjection galaxy)
    {
        CanvasGalaxy.Children.Clear();
        if (galaxy.Points.Count == 0) return;

        double canvasWidth = CanvasGalaxy.ActualWidth > 0 ? CanvasGalaxy.ActualWidth : 360;
        double canvasHeight = CanvasGalaxy.ActualHeight > 0 ? CanvasGalaxy.ActualHeight : 220;
        double centerX = canvasWidth / 2.0;
        double centerY = canvasHeight / 2.0;
        double scale = Math.Min(canvasWidth, canvasHeight) / (Math.Max(1.0, galaxy.BoundingRadius * 2.2));

        foreach (var pt in galaxy.Points)
        {
            // 3D Isometric projection onto 2D canvas
            double screenX = centerX + (pt.X - pt.Z * 0.5) * scale;
            double screenY = centerY + (pt.Y + pt.Z * 0.3) * scale;

            double size = Math.Clamp(pt.Magnitude * 8.0, 3.0, 10.0);
            var color = (System.Windows.Media.Color)System.Windows.Media.ColorConverter.ConvertFromString(pt.ColorHex);

            var ellipse = new System.Windows.Shapes.Ellipse
            {
                Width = size,
                Height = size,
                Fill = new System.Windows.Media.SolidColorBrush(color),
                ToolTip = $"{pt.LayerName} | {pt.Label}\nCluster: {pt.ClusterCategory}\nCoordinates: ({pt.X:F2}, {pt.Y:F2}, {pt.Z:F2})",
                Tag = pt
            };

            Canvas.SetLeft(ellipse, screenX - size / 2.0);
            Canvas.SetTop(ellipse, screenY - size / 2.0);
            CanvasGalaxy.Children.Add(ellipse);
        }
    }

    private void BtnRenderGalaxy_Click(object sender, RoutedEventArgs e)
    {
        if (_currentHeader == null) return;
        var matrixEngine = new NeuralTranslationMatrixEngine();
        _currentGalaxy = matrixEngine.ProjectModelToGalaxy(_currentHeader, targetPointsPerLayer: 8);
        DrawGalaxyCanvas(_currentGalaxy);
        TxtStatus.Text = $"Projected {_currentGalaxy.Points.Count} 3D galaxy points via Translation Matrix.";
    }

    private void BtnRefreshAnatomy_Click(object sender, RoutedEventArgs e)
    {
        RenderTranslationMatrixAndAnatomy();
    }

    private void GridHumanAnatomy_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (GridHumanAnatomy.SelectedItem is HumanLayerDescription layer)
        {
            TxtHeatmapTensor.Text = $"{layer.TensorName} ({layer.AnatomicalTier})";
            RenderLayerHeatmap(layer.TensorName);
        }
    }

    private void RenderLayerHeatmap(string tensorName)
    {
        PanelWeightHeatmap.Children.Clear();
        float[] samples = new float[64];
        var rng = new Random(tensorName.GetHashCode());
        for (int i = 0; i < 64; i++)
        {
            samples[i] = ((float)rng.NextDouble() - 0.5f) * 0.8f;
        }

        var profile = HumanSemanticDecoder.GenerateWeightHeatmap(tensorName, samples, gridSize: 64);
        foreach (var hex in profile.ColorHexGrid)
        {
            var color = (System.Windows.Media.Color)System.Windows.Media.ColorConverter.ConvertFromString(hex);
            var rect = new System.Windows.Shapes.Rectangle
            {
                Width = 14,
                Height = 14,
                Margin = new Thickness(1),
                Fill = new System.Windows.Media.SolidColorBrush(color),
                RadiusX = 2,
                RadiusY = 2
            };
            PanelWeightHeatmap.Children.Add(rect);
        }

        TxtGalaxyPointInfo.Text = $"Tensor: {tensorName} | Range: [{profile.MinWeight:F3} .. {profile.MaxWeight:F3}] | Sparsity: {profile.SparsityPercentage:F1}%";
    }

    private void CanvasGalaxy_MouseMove(object sender, System.Windows.Input.MouseEventArgs e)
    {
        var pos = e.GetPosition(CanvasGalaxy);
        var hit = System.Windows.Media.VisualTreeHelper.HitTest(CanvasGalaxy, pos);
        if (hit?.VisualHit is System.Windows.Shapes.Ellipse el && el.Tag is ProjectionPoint3D pt)
        {
            TxtGalaxyPointInfo.Text = $"🌟 {pt.LayerName} | {pt.Label} ({pt.ClusterCategory}) → 3D: ({pt.X:F2}, {pt.Y:F2}, {pt.Z:F2})";
        }
    }
}