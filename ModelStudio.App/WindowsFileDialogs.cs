using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using Microsoft.Win32;
using ModelStudio.Core.Creation;

namespace ModelStudio.App;

/// <summary>
/// Native Windows File Manager / Shell Common Item Dialog helper (IFileOpenDialog / IFileSaveDialog).
/// Uses native Win32 APIs (mpr.dll WNet, advapi32.dll HKCU\Network, and shell32.dll SHCreateItemFromParsingName)
/// to expose reachable mapped NAS drives (e.g. N: -> \\nas\share), active SMB UNC shares, and the Windows
/// Network neighborhood (FOLDERID_NetworkFolder) directly inside standard Windows Open/Save/Folder dialogs,
/// including when launched from UAC-elevated terminals.
/// </summary>
public static class WindowsFileDialogs
{
    /// <summary>Native Windows Shell Known Folder GUID for Network (FOLDERID_NetworkFolder).</summary>
    private static readonly Guid FolderIdNetwork = new("D20BEEC4-5CA8-4905-AE3B-BF251EA09B53");
    private static readonly Guid IidShellItem = new("43826d1e-e718-42ee-bc55-a1e261c37bfe");

    private static readonly object CacheLock = new();
    private static List<string> _reachableNetworkPlaces = [];
    private static Task? _warmTask;

    /// <summary>
    /// Asynchronously probes all discovered Windows mapped NAS drives &amp; SMB shares (mpr.dll + HKCU\Network)
    /// and validates Shell parsing via SHCreateItemFromParsingName with a strict per-share timeout so offline
    /// servers never stall the Windows File Manager dialog.
    /// </summary>
    public static Task WarmNetworkPlacesAsync()
    {
        lock (CacheLock)
        {
            if (_warmTask is not null && !_warmTask.IsCompleted)
                return _warmTask;

            _warmTask = Task.Run(ProbeReachableNetworkPlaces);
            return _warmTask;
        }
    }

    public static IReadOnlyList<string> GetCachedReachableNetworkPlaces()
    {
        Task? pending;
        lock (CacheLock) pending = _warmTask;

        if (pending is null)
            pending = WarmNetworkPlacesAsync();

        if (!pending.IsCompleted)
            try { pending.Wait(450); } catch { }

        lock (CacheLock)
            return [.. _reachableNetworkPlaces];
    }

    private static void ProbeReachableNetworkPlaces()
    {
        var discovered = NetworkStoragePaths.ListNetworkRoots();
        if (discovered.Count == 0)
        {
            lock (CacheLock) _reachableNetworkPlaces = [];
            return;
        }

        var verified = new List<string>();
        var probeTasks = discovered.Select(root => Task.Run(() =>
        {
            var candidate = root.Path;
            if (string.IsNullOrWhiteSpace(candidate)) return (string?)null;
            return IsReachableShellPath(candidate) ? candidate : null;
        })).ToArray();

        try
        {
            Task.WaitAll(probeTasks, TimeSpan.FromMilliseconds(900));
        }
        catch { }

        foreach (var t in probeTasks)
        {
            if (t.IsCompletedSuccessfully && !string.IsNullOrWhiteSpace(t.Result))
                verified.Add(t.Result!);
        }

        lock (CacheLock)
            _reachableNetworkPlaces = verified.Distinct(StringComparer.OrdinalIgnoreCase).ToList();
    }

    private static bool IsReachableShellPath(string path)
    {
        try
        {
            if (!Directory.Exists(path))
                return false;

            Guid iid = IidShellItem;
            int hr = SHCreateItemFromParsingName(path, IntPtr.Zero, ref iid, out IntPtr item);
            if (hr == 0 && item != IntPtr.Zero)
            {
                Marshal.Release(item);
                return true;
            }
            return false;
        }
        catch
        {
            return false;
        }
    }

    public static OpenFileDialog CreateOpenFileDialog(string title, string filter, string? initialPath = null)
    {
        var dlg = new OpenFileDialog
        {
            Title = title,
            Filter = filter,
            DereferenceLinks = true,
            AddToRecent = true
        };
        ApplyInitialDirectory(dlg, initialPath);
        AttachNetworkPlaces(dlg);
        return dlg;
    }

    public static SaveFileDialog CreateSaveFileDialog(string title, string filter, string? defaultFileName = null, string? initialPath = null)
    {
        var dlg = new SaveFileDialog
        {
            Title = title,
            Filter = filter,
            FileName = defaultFileName ?? string.Empty,
            DereferenceLinks = true,
            AddToRecent = true
        };
        ApplyInitialDirectory(dlg, initialPath);
        AttachNetworkPlaces(dlg);
        return dlg;
    }

    public static OpenFolderDialog CreateOpenFolderDialog(string title, string? initialPath = null)
    {
        var dlg = new OpenFolderDialog
        {
            Title = title,
            DereferenceLinks = true,
            AddToRecent = true
        };
        ApplyInitialDirectory(dlg, initialPath);
        AttachNetworkPlaces(dlg);
        return dlg;
    }

    public static string? ShowOpenFile(Window? owner, string title, string filter, string? initialPath = null)
    {
        var dlg = CreateOpenFileDialog(title, filter, initialPath);
        bool ok = owner is not null ? dlg.ShowDialog(owner) == true : dlg.ShowDialog() == true;
        return ok ? NetworkStoragePaths.ExpandAndResolvePath(dlg.FileName) : null;
    }

    public static string? ShowSaveFile(Window? owner, string title, string filter, string? defaultFileName = null, string? initialPath = null)
    {
        var dlg = CreateSaveFileDialog(title, filter, defaultFileName, initialPath);
        bool ok = owner is not null ? dlg.ShowDialog(owner) == true : dlg.ShowDialog() == true;
        return ok ? NetworkStoragePaths.ExpandAndResolvePath(dlg.FileName) : null;
    }

    public static string? ShowOpenFolder(Window? owner, string title, string? initialPath = null)
    {
        var dlg = CreateOpenFolderDialog(title, initialPath);
        bool ok = owner is not null ? dlg.ShowDialog(owner) == true : dlg.ShowDialog() == true;
        return ok ? NetworkStoragePaths.ExpandAndResolvePath(dlg.FolderName) : null;
    }

    private static void AttachNetworkPlaces(CommonItemDialog dialog)
    {
        try
        {
            var places = new List<FileDialogCustomPlace>();
            foreach (var netPath in GetCachedReachableNetworkPlaces())
                places.Add(new FileDialogCustomPlace(netPath));

            // Always include the native Windows Network Shell folder so unmapped SMB/NAS hosts can be browsed directly
            places.Add(new FileDialogCustomPlace(FolderIdNetwork));
            dialog.CustomPlaces = places;
        }
        catch
        {
            // Never block dialog display if Shell rejects a custom place
        }
    }

    private static void ApplyInitialDirectory(CommonItemDialog dialog, string? initialPath)
    {
        if (string.IsNullOrWhiteSpace(initialPath)) return;
        try
        {
            var resolved = NetworkStoragePaths.ExpandAndResolvePath(initialPath);
            var dir = File.Exists(resolved) ? Path.GetDirectoryName(resolved) : resolved;
            if (!string.IsNullOrWhiteSpace(dir) && Directory.Exists(dir))
                dialog.InitialDirectory = dir;
        }
        catch { }
    }

    [DllImport("shell32.dll", CharSet = CharSet.Unicode)]
    private static extern int SHCreateItemFromParsingName(
        string pszPath,
        IntPtr pbc,
        [In] ref Guid riid,
        out IntPtr ppv);
}
