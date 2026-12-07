using System;
using System.Diagnostics;
using System.IO;

namespace ModelStudio.Launcher;

/// <summary>
/// Unified root entrypoint so `dotnet run` works directly from the repository root:
/// - `dotnet run`              -> Launches ModelStudio IDE WPF app on Windows (or CLI help on Linux/macOS)
/// - `dotnet run -- ui`        -> Launches ModelStudio IDE WPF app on Windows
/// - `dotnet run -- test`      -> Runs ModelStudio.Tests via `dotnet test`
/// - `dotnet run -- <command>` -> Delegates directly to ModelStudio.Core CLI
/// </summary>
internal static class Program
{
    [STAThread]
    private static int Main(string[] args)
    {
        if (args.Length == 0)
        {
#if MODELSTUDIO_WINDOWS_UI
            return LaunchWpfIde();
#else
            return ModelStudio.Core.Program.Main(["--help"]).GetAwaiter().GetResult();
#endif
        }

        string cmd = args[0].ToLowerInvariant();
        return cmd switch
        {
            "ui" or "gui" or "ide" or "studio" => LaunchUiOrNotify(),
            "test" or "tests" => RunTestSuite(args[1..]),
            _ => ModelStudio.Core.Program.Main(args).GetAwaiter().GetResult()
        };
    }

    private static int LaunchUiOrNotify()
    {
#if MODELSTUDIO_WINDOWS_UI
        return LaunchWpfIde();
#else
        Console.Error.WriteLine("The ModelStudio IDE WPF desktop UI requires Windows. All CLI commands (`dotnet run -- --help`) run natively on Linux/macOS.");
        return 1;
#endif
    }

    private static int RunTestSuite(string[] extraArgs)
    {
        var testProj = FindTestProject();
        if (testProj is null)
        {
            Console.Error.WriteLine("Could not locate ModelStudio.Tests/ModelStudio.Tests.csproj from the current directory.");
            return 1;
        }

        var psi = new ProcessStartInfo
        {
            FileName = "dotnet",
            UseShellExecute = false
        };
        psi.ArgumentList.Add("test");
        psi.ArgumentList.Add(testProj);
        foreach (var a in extraArgs)
            psi.ArgumentList.Add(a);

        using var proc = Process.Start(psi);
        if (proc is null)
            return 1;
        proc.WaitForExit();
        return proc.ExitCode;
    }

    private static string? FindTestProject()
    {
        foreach (var seed in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
        {
            var dir = new DirectoryInfo(seed);
            for (int i = 0; i < 6 && dir is not null; i++, dir = dir.Parent)
            {
                var candidate = Path.Combine(dir.FullName, "ModelStudio.Tests", "ModelStudio.Tests.csproj");
                if (File.Exists(candidate))
                    return candidate;
            }
        }
        return null;
    }

#if MODELSTUDIO_WINDOWS_UI
    private static int LaunchWpfIde()
    {
        var app = new System.Windows.Application
        {
            ShutdownMode = System.Windows.ShutdownMode.OnMainWindowClose
        };
        app.Resources.MergedDictionaries.Add(new System.Windows.ResourceDictionary
        {
            Source = new Uri("pack://application:,,,/ModelStudio.App;component/Themes/StudioTheme.xaml", UriKind.Absolute)
        });
        app.DispatcherUnhandledException += (_, e) =>
        {
            System.Windows.MessageBox.Show(
                $"ModelStudio IDE caught an unexpected error:\n\n{e.Exception.Message}",
                "ModelStudio IDE",
                System.Windows.MessageBoxButton.OK,
                System.Windows.MessageBoxImage.Warning);
            e.Handled = true;
        };
        var window = new ModelStudio.App.MainWindow();
        app.Run(window);
        return 0;
    }
#endif
}
