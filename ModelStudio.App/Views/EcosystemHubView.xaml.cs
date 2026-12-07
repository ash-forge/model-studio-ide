using System;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using Microsoft.Win32;
using ModelStudio.Core.Creation;

namespace ModelStudio.App.Views;

public partial class EcosystemHubView : UserControl
{
    public event Action<string>? StatusChanged;
    public event Action<string>? OpenModelInInspectorRequested;

    private string? _customWorkspaceRoot;

    public EcosystemHubView()
    {
        InitializeComponent();
        Loaded += (_, _) => _ = RefreshAsync();
    }

    public async Task RefreshAsync()
    {
        TxtWorkspaceRoot.Text = "Workspace Root: Scanning sibling studios...";
        var result = await Task.Run(() => StudioEcosystemHub.Discover(_customWorkspaceRoot));
        TxtWorkspaceRoot.Text = $"Workspace Root: {result.WorkspaceRoot ?? "(click Workspace Root... to choose folder)"}";
        ListStudios.ItemsSource = result.Studios;
        GridArtifacts.ItemsSource = result.Artifacts;
        StatusChanged?.Invoke($"Ecosystem Hub found {result.Studios.Count(s => s.IsDetected)} studio(s) and {result.Artifacts.Count} model artifact(s).");
    }

    private void BtnPickWorkspace_Click(object sender, RoutedEventArgs e)
    {
        var picked = WindowsFileDialogs.ShowOpenFolder(
            Window.GetWindow(this),
            "Select Parent Workspace Folder Containing Sibling Studios",
            _customWorkspaceRoot);
        if (!string.IsNullOrWhiteSpace(picked))
        {
            _customWorkspaceRoot = picked;
            _ = RefreshAsync();
        }
    }

    private void BtnRefreshHub_Click(object sender, RoutedEventArgs e) => _ = RefreshAsync();

    private void BtnLaunchStudio_Click(object sender, RoutedEventArgs e)
    {
        if (sender is not Button { Tag: StudioSiblingInfo info }) return;
        if (!info.IsDetected || string.IsNullOrWhiteSpace(info.DirectoryPath))
        {
            MessageBox.Show($"{info.DisplayName} was not found under the current workspace root.", "Studio Not Found", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }

        if (!string.IsNullOrWhiteSpace(info.ExecutablePath) && File.Exists(info.ExecutablePath))
        {
            try
            {
                Process.Start(new ProcessStartInfo(info.ExecutablePath)
                {
                    WorkingDirectory = Path.GetDirectoryName(info.ExecutablePath) ?? info.DirectoryPath,
                    UseShellExecute = true
                });
                StatusChanged?.Invoke($"Launched {info.DisplayName}.");
                return;
            }
            catch (Exception ex)
            {
                MessageBox.Show($"Could not launch {info.DisplayName}:\n{ex.Message}", "Launch Error", MessageBoxButton.OK, MessageBoxImage.Error);
                return;
            }
        }

        MessageBox.Show($"{info.DisplayName} source folder was found at:\n{info.DirectoryPath}\n\nNo compiled binary was detected yet — opening folder so you can build or run it.", "Not Built Yet", MessageBoxButton.OK, MessageBoxImage.Information);
        OpenFolder(info.DirectoryPath);
    }

    private void BtnOpenStudioFolder_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button { Tag: StudioSiblingInfo { DirectoryPath: string dir } } && Directory.Exists(dir))
            OpenFolder(dir);
    }

    private void BtnInspectSelectedArtifact_Click(object sender, RoutedEventArgs e)
    {
        if (GridArtifacts.SelectedItem is EcosystemModelArtifact art && File.Exists(art.FullPath))
            OpenModelInInspectorRequested?.Invoke(art.FullPath);
    }

    private void GridArtifacts_MouseDoubleClick(object sender, MouseButtonEventArgs e)
    {
        if (GridArtifacts.SelectedItem is EcosystemModelArtifact art && File.Exists(art.FullPath))
            OpenModelInInspectorRequested?.Invoke(art.FullPath);
    }

    private static void OpenFolder(string path)
    {
        try { Process.Start(new ProcessStartInfo(path) { UseShellExecute = true }); }
        catch { }
    }
}
