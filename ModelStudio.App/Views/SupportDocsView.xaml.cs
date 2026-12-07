using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Microsoft.Win32;
using ModelStudio.Core.Creation;

namespace ModelStudio.App.Views;

public partial class SupportDocsView : UserControl
{
    public event Action<string>? StatusChanged;
    public event Action<int>? JumpToCreationStepRequested;

    private string _activeCategory = "All";
    private List<DocGuide> _visibleGuides = [];
    private DatasetResource? _selectedDataset;

    public SupportDocsView()
    {
        InitializeComponent();
        BuildCategoryPills();
        RefreshGuideList();
    }

    public void SelectGuideById(string guideId)
    {
        _activeCategory = "All";
        EditDocSearch.Text = string.Empty;
        RefreshGuideList();
        var match = _visibleGuides.FirstOrDefault(g => g.Id.Equals(guideId, StringComparison.OrdinalIgnoreCase));
        if (match is not null)
            ListGuides.SelectedItem = match;
    }

    private void BuildCategoryPills()
    {
        PanelCategoryPills.Children.Clear();
        var pillStyle = TryFindResource("PresetPillRadio") as Style;

        foreach (var cat in StudioDocsLibrary.Categories)
        {
            var rb = new RadioButton
            {
                Content = cat,
                Tag = cat,
                GroupName = "DocsCategoryPills",
                IsChecked = cat == "All"
            };
            if (pillStyle is not null)
                rb.Style = pillStyle;

            rb.Checked += (_, _) =>
            {
                _activeCategory = cat;
                RefreshGuideList();
            };
            PanelCategoryPills.Children.Add(rb);
        }
    }

    private void EditDocSearch_TextChanged(object sender, TextChangedEventArgs e)
    {
        if (!IsLoaded) return;
        RefreshGuideList();
    }

    private void RefreshGuideList()
    {
        var previousId = (ListGuides.SelectedItem as DocGuide)?.Id;
        _visibleGuides = StudioDocsLibrary.Search(EditDocSearch?.Text, _activeCategory);
        ListGuides.ItemsSource = _visibleGuides;
        TxtGuideCount.Text = $"GUIDES ({_visibleGuides.Count})";

        if (_visibleGuides.Count == 0)
        {
            RenderEmptySearchState();
            return;
        }

        var next = _visibleGuides.FirstOrDefault(g => g.Id == previousId) ?? _visibleGuides[0];
        ListGuides.SelectedItem = next;
    }

    private void ListGuides_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (ListGuides.SelectedItem is DocGuide guide)
            RenderGuide(guide);
    }

    private void RenderEmptySearchState()
    {
        TxtGuideBadge.Text = "NO MATCH";
        TxtGuideCategory.Text = _activeCategory;
        TxtGuideTitle.Text = "No guides matched your search";
        TxtGuideSummary.Text = "Try searching for 'TinyStories', 'FineWeb', 'JSONL', 'CUDA', 'TPU', 'Q8_0', 'SLERP', or switch category to 'All'.";
        PanelSections.Children.Clear();
        PanelSnippets.Children.Clear();
        PanelDatasetsCard.Visibility = Visibility.Collapsed;
    }

    private void RenderGuide(DocGuide guide)
    {
        TxtGuideBadge.Text = guide.Badge;
        TxtGuideCategory.Text = guide.Category;
        TxtGuideTitle.Text = guide.Title;
        TxtGuideSummary.Text = guide.Summary;

        // Render structured readable sections
        PanelSections.Children.Clear();
        var headingBrush = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#22D3EE"));
        var bodyBrush = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#CBD5E1"));
        var tipBg = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#0F2430"));
        var tipBorder = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#0E7490"));
        var tipText = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#A5F3FC"));
        var cardBg = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#0F131C"));
        var cardBorder = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#222938"));

        foreach (var sec in guide.Sections)
        {
            var stack = new StackPanel();
            stack.Children.Add(new TextBlock
            {
                Text = sec.Heading,
                FontSize = 13,
                FontWeight = FontWeights.Bold,
                Foreground = headingBrush,
                Margin = new Thickness(0, 0, 0, 6),
                TextWrapping = TextWrapping.Wrap
            });
            stack.Children.Add(new TextBlock
            {
                Text = sec.Body,
                FontSize = 12,
                Foreground = bodyBrush,
                LineHeight = 19,
                TextWrapping = TextWrapping.Wrap
            });

            if (!string.IsNullOrWhiteSpace(sec.CalloutTip))
            {
                stack.Children.Add(new Border
                {
                    Background = tipBg,
                    BorderBrush = tipBorder,
                    BorderThickness = new Thickness(3, 0, 0, 0),
                    CornerRadius = new CornerRadius(4),
                    Padding = new Thickness(10, 7, 10, 7),
                    Margin = new Thickness(0, 8, 0, 0),
                    Child = new TextBlock
                    {
                        Text = sec.CalloutTip,
                        FontSize = 11.5,
                        Foreground = tipText,
                        TextWrapping = TextWrapping.Wrap
                    }
                });
            }

            PanelSections.Children.Add(new Border
            {
                Background = cardBg,
                BorderBrush = cardBorder,
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(8),
                Padding = new Thickness(13, 11, 13, 11),
                Margin = new Thickness(0, 0, 0, 10),
                Child = stack
            });
        }

        // Curated Open Datasets table
        if (guide.Datasets.Length > 0)
        {
            PanelDatasetsCard.Visibility = Visibility.Visible;
            GridDatasets.ItemsSource = guide.Datasets;
            GridDatasets.SelectedIndex = 0;
        }
        else
        {
            PanelDatasetsCard.Visibility = Visibility.Collapsed;
            _selectedDataset = null;
        }

        // Copyable Snippets & Templates
        PanelSnippets.Children.Clear();
        var primaryBtnStyle = TryFindResource("PrimaryBtn") as Style;
        var secondaryBtnStyle = TryFindResource("SecondaryBtn") as Style;

        foreach (var sn in guide.Snippets)
        {
            var headerDock = new DockPanel { Margin = new Thickness(0, 0, 0, 6) };
            var btnRow = new StackPanel { Orientation = Orientation.Horizontal };
            DockPanel.SetDock(btnRow, Dock.Right);

            var copyBtn = new Button
            {
                Content = "Copy",
                Padding = new Thickness(10, 4, 10, 4),
                FontSize = 11,
                Margin = new Thickness(0, 0, 6, 0)
            };
            if (primaryBtnStyle is not null) copyBtn.Style = primaryBtnStyle;
            copyBtn.Click += async (_, _) =>
            {
                CopyToClipboard(sn.Code, $"Copied '{sn.Title}' to clipboard.");
                copyBtn.Content = "Copied!";
                await Task.Delay(1400);
                copyBtn.Content = "Copy";
            };
            btnRow.Children.Add(copyBtn);

            if (!string.IsNullOrWhiteSpace(sn.SuggestedFileName))
            {
                var saveBtn = new Button
                {
                    Content = "Save File...",
                    Padding = new Thickness(10, 4, 10, 4),
                    FontSize = 11
                };
                if (secondaryBtnStyle is not null) saveBtn.Style = secondaryBtnStyle;
                saveBtn.Click += (_, _) => SaveSnippetToFile(sn.Code, sn.SuggestedFileName);
                btnRow.Children.Add(saveBtn);
            }

            headerDock.Children.Add(btnRow);

            var titleStack = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            titleStack.Children.Add(new Border
            {
                Background = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#231B3B")),
                BorderBrush = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#8B5CF6")),
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(4),
                Padding = new Thickness(6, 1, 6, 1),
                Margin = new Thickness(0, 0, 8, 0),
                VerticalAlignment = VerticalAlignment.Center,
                Child = new TextBlock
                {
                    Text = sn.Language.ToUpperInvariant(),
                    FontSize = 9,
                    FontWeight = FontWeights.Bold,
                    Foreground = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#C4B5FD"))
                }
            });
            titleStack.Children.Add(new TextBlock
            {
                Text = sn.Title,
                FontSize = 12.5,
                FontWeight = FontWeights.Bold,
                Foreground = Brushes.White,
                VerticalAlignment = VerticalAlignment.Center
            });
            headerDock.Children.Add(titleStack);

            var cardStack = new StackPanel();
            cardStack.Children.Add(headerDock);
            if (!string.IsNullOrWhiteSpace(sn.Description))
            {
                cardStack.Children.Add(new TextBlock
                {
                    Text = sn.Description,
                    FontSize = 11.5,
                    Foreground = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#94A3B8")),
                    TextWrapping = TextWrapping.Wrap,
                    Margin = new Thickness(0, 0, 0, 6)
                });
            }

            cardStack.Children.Add(new TextBox
            {
                Text = sn.Code,
                IsReadOnly = true,
                AcceptsReturn = true,
                FontFamily = new FontFamily("Consolas"),
                FontSize = 11.5,
                Background = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#0B0D14")),
                Foreground = new SolidColorBrush((Color)ColorConverter.ConvertFromString("#E2E8F0")),
                Padding = new Thickness(10),
                MaxHeight = 220,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                HorizontalScrollBarVisibility = ScrollBarVisibility.Auto
            });

            PanelSnippets.Children.Add(new Border
            {
                Background = cardBg,
                BorderBrush = cardBorder,
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(8),
                Padding = new Thickness(12),
                Margin = new Thickness(0, 0, 0, 10),
                Child = cardStack
            });
        }

        ReaderScroll.ScrollToTop();
    }

    private void GridDatasets_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (GridDatasets.SelectedItem is not DatasetResource ds) return;
        _selectedDataset = ds;
        TxtSelectedDatasetName.Text = $"{ds.Name}  •  {ds.License}";
        TxtSelectedDatasetNotes.Text = $"{ds.Notes}  (Best presets: {ds.RecommendedPresets})";
        TxtSelectedDatasetSnippet.Text = ds.DownloadSnippet;
    }

    private void BtnOpenDatasetUrl_Click(object sender, RoutedEventArgs e)
    {
        if (_selectedDataset is null || string.IsNullOrWhiteSpace(_selectedDataset.Url)) return;
        try
        {
            Process.Start(new ProcessStartInfo(_selectedDataset.Url) { UseShellExecute = true });
            StatusChanged?.Invoke($"Opened {_selectedDataset.Name} dataset page in browser.");
        }
        catch (Exception ex)
        {
            MessageBox.Show($"Could not open URL:\n{ex.Message}", "Open URL Failed", MessageBoxButton.OK, MessageBoxImage.Warning);
        }
    }

    private async void BtnCopyDatasetScript_Click(object sender, RoutedEventArgs e)
    {
        if (_selectedDataset is null) return;
        CopyToClipboard(_selectedDataset.DownloadSnippet, $"Copied download script for {_selectedDataset.Name}.");
        BtnCopyDatasetScript.Content = "Copied!";
        await Task.Delay(1400);
        BtnCopyDatasetScript.Content = "Copy Script";
    }

    private void BtnSaveDatasetScript_Click(object sender, RoutedEventArgs e)
    {
        if (_selectedDataset is null) return;
        var slug = new string(_selectedDataset.Name.ToLowerInvariant().Select(ch => char.IsLetterOrDigit(ch) ? ch : '_').ToArray()).Trim('_');
        SaveSnippetToFile(_selectedDataset.DownloadSnippet, $"download_{slug}.py");
    }

    private void BtnExportMarkdown_Click(object sender, RoutedEventArgs e)
    {
        var savePath = WindowsFileDialogs.ShowSaveFile(
            Window.GetWindow(this),
            "Export Complete ModelStudio IDE Support Handbook",
            "Markdown Document (*.md)|*.md|All Files (*.*)|*.*",
            "ModelStudio_IDE_Handbook.md");
        if (string.IsNullOrWhiteSpace(savePath)) return;

        File.WriteAllText(savePath, StudioDocsLibrary.ExportAllAsMarkdown());
        StatusChanged?.Invoke($"Exported complete handbook to {savePath}");
    }

    private void CopyToClipboard(string text, string statusMessage)
    {
        try
        {
            Clipboard.SetText(text);
            StatusChanged?.Invoke(statusMessage);
        }
        catch (Exception ex)
        {
            StatusChanged?.Invoke($"Clipboard busy: {ex.Message}");
        }
    }

    private void SaveSnippetToFile(string content, string suggestedName)
    {
        var savePath = WindowsFileDialogs.ShowSaveFile(
            Window.GetWindow(this),
            "Save Template / Script",
            "All Files (*.*)|*.*",
            suggestedName);
        if (string.IsNullOrWhiteSpace(savePath)) return;

        File.WriteAllText(savePath, content);
        StatusChanged?.Invoke($"Saved template to {savePath}");
    }

    private void BtnJumpStep1_Click(object sender, RoutedEventArgs e) => JumpToCreationStepRequested?.Invoke(0);
    private void BtnJumpStep2_Click(object sender, RoutedEventArgs e) => JumpToCreationStepRequested?.Invoke(1);
    private void BtnJumpStep3_Click(object sender, RoutedEventArgs e) => JumpToCreationStepRequested?.Invoke(2);
}
