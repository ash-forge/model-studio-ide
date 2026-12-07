using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;

namespace ModelStudio.Core.Creation;

/// <summary>Represents a discovered local drive, mapped Windows network drive, active SMB UNC share, or Linux/macOS network mount.</summary>
public sealed record NetworkStorageRoot(
    string DisplayLabel,
    string Path,
    string? DriveLetter,
    string? RemoteTarget,
    bool IsNetwork,
    bool IsMountedInCurrentToken);

/// <summary>
/// Cross-platform, zero-NuGet local &amp; network/NAS storage discovery and path resolution engine.
/// Uses native Windows APIs (mpr.dll WNetOpenEnumW/WNetEnumResourceW/WNetGetConnectionW and
/// advapi32.dll HKCU\Network) so mapped NAS drives (e.g. N: -> \\nas\share) and SMB/UNC shares
/// are discoverable and transparently usable even inside UAC-elevated Administrator terminals.
/// Also discovers Linux NFS/CIFS/SMB/SSHFS/FUSE mounts via /proc/mounts.
/// </summary>
public static class NetworkStoragePaths
{
    private static readonly IntPtr HkeyCurrentUser = new(unchecked((int)0x80000001));
    private const uint KeyRead = 0x20019;
    private const uint RegSz = 1;
    private const uint RegExpandSz = 2;

    private const uint ResourceConnected = 1;
    private const uint ResourceRemembered = 3;
    private const uint ResourceTypeDisk = 1;

    private static readonly HashSet<string> NetworkFsTypes = new(StringComparer.OrdinalIgnoreCase)
    {
        "cifs", "smb3", "smbfs", "nfs", "nfs4", "fuse.sshfs", "fuse.rclone",
        "fuse.gcsfuse", "9p", "davfs", "glusterfs", "ceph", "lustre", "afpfs"
    };

    private static readonly HashSet<string> IgnoredNasSegments = new(StringComparer.OrdinalIgnoreCase)
    {
        "#recycle", "@eaDir", ".recycle", "$recycle.bin", "system volume information",
        ".trash", ".trash-1000", "@snapshot", "#snapshot", ".zfs", ".spotlight-v100", ".fseventsd"
    };

    private static readonly HashSet<string> IgnoredJunkFiles = new(StringComparer.OrdinalIgnoreCase)
    {
        "thumbs.db", ".ds_store", "desktop.ini"
    };

    public static bool IsUncPath(string? path) =>
        !string.IsNullOrWhiteSpace(path) &&
        (path.StartsWith(@"\\", StringComparison.Ordinal) || path.StartsWith("//", StringComparison.Ordinal));

    /// <summary>Returns true if a file lives inside a known NAS recycle/snapshot/metadata directory (e.g. #recycle, @eaDir) or is OS metadata junk.</summary>
    public static bool IsIgnoredNasOrSystemPath(string fullPath)
    {
        if (string.IsNullOrWhiteSpace(fullPath)) return false;
        var fileName = Path.GetFileName(fullPath);
        if (!string.IsNullOrEmpty(fileName) && IgnoredJunkFiles.Contains(fileName))
            return true;

        foreach (var seg in fullPath.Split(['\\', '/'], StringSplitOptions.RemoveEmptyEntries))
        {
            if (IgnoredNasSegments.Contains(seg) || seg.StartsWith(".Trash-", StringComparison.OrdinalIgnoreCase))
                return true;
        }
        return false;
    }

    /// <summary>
    /// Safely enumerates files recursively across local disks and SMB/NAS shares without crashing on
    /// inaccessible system/recycle folders (#recycle, @eaDir, #snapshot, $RECYCLE.BIN) or reparse loops.
    /// </summary>
    public static IEnumerable<string> SafeEnumerateFiles(string rootDir, string searchPattern = "*")
    {
        var resolved = ExpandAndResolvePath(rootDir);
        if (!Directory.Exists(resolved)) yield break;

        var opts = new EnumerationOptions
        {
            RecurseSubdirectories = true,
            IgnoreInaccessible = true,
            ReturnSpecialDirectories = false,
            AttributesToSkip = FileAttributes.System | FileAttributes.ReparsePoint
        };

        foreach (var f in Directory.EnumerateFiles(resolved, searchPattern, opts))
        {
            if (IsIgnoredNasOrSystemPath(f)) continue;
            yield return f;
        }
    }

    /// <summary>
    /// Expands '~', '$HOME', environment variables, and (on Windows) transparently resolves mapped NAS
    /// drive letters hidden by UAC split-token elevation (e.g. N:\datasets -> \\server\share\datasets).
    /// </summary>
    public static string ExpandAndResolvePath(string rawPath)
    {
        if (string.IsNullOrWhiteSpace(rawPath)) return Environment.CurrentDirectory;
        var p = rawPath.Trim().Trim('"');

        var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (string.IsNullOrWhiteSpace(home))
            home = Environment.GetEnvironmentVariable("HOME") ?? Environment.GetEnvironmentVariable("USERPROFILE") ?? "";

        if (!string.IsNullOrEmpty(home))
        {
            if (p == "~") p = home;
            else if (p.StartsWith("~/", StringComparison.Ordinal) || p.StartsWith("~\\", StringComparison.Ordinal))
                p = Path.Combine(home, p[2..]);
            else if (p.Equals("$HOME", StringComparison.Ordinal))
                p = home;
            else if (p.StartsWith("$HOME/", StringComparison.Ordinal) || p.StartsWith("$HOME\\", StringComparison.Ordinal))
                p = Path.Combine(home, p[6..]);
        }

        p = Environment.ExpandEnvironmentVariables(p);

        if (OperatingSystem.IsWindows() && p.Length >= 2 && char.IsLetter(p[0]) && p[1] == ':')
        {
            var driveRoot = $"{char.ToUpperInvariant(p[0])}:\\";
            if (!Directory.Exists(driveRoot))
            {
                var letter = char.ToUpperInvariant(p[0]).ToString();
                var remote = TryResolveMappedDriveLetter(letter);
                if (!string.IsNullOrWhiteSpace(remote))
                {
                    var suffix = p.Length > 2 ? p[2..].TrimStart('\\', '/') : "";
                    p = string.IsNullOrEmpty(suffix) ? remote : Path.Combine(remote, suffix);
                }
            }
        }

        try { return Path.GetFullPath(p); }
        catch { return p; }
    }

    /// <summary>
    /// Resolves a single Windows drive letter (e.g. "N" or "N:") to its UNC RemotePath via mpr.dll WNetGetConnectionW
    /// or HKCU\Network registry (for elevated UAC sessions).
    /// </summary>
    public static string? TryResolveMappedDriveLetter(string driveLetter)
    {
        if (!OperatingSystem.IsWindows() || string.IsNullOrWhiteSpace(driveLetter)) return null;
        var letter = char.ToUpperInvariant(driveLetter.Trim()[0]);
        if (!char.IsLetter(letter)) return null;

        var wnet = TryGetWNetConnection($"{letter}:");
        if (!string.IsNullOrWhiteSpace(wnet)) return wnet;

        foreach (var (mappedLetter, remotePath) in EnumerateRegistryMappedNetworkDrives())
        {
            if (mappedLetter.Length == 1 && char.ToUpperInvariant(mappedLetter[0]) == letter)
                return remotePath;
        }
        return null;
    }

    /// <summary>
    /// Enumerates all local drives, mapped Windows network drives (mpr.dll + HKCU\Network),
    /// active SMB/UNC connections, and Linux network mounts.
    /// </summary>
    public static IReadOnlyList<NetworkStorageRoot> ListStorageRoots()
    {
        var roots = new List<NetworkStorageRoot>();
        var seenPaths = new HashSet<string>(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);
        var seenRemotes = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        if (OperatingSystem.IsWindows())
        {
            // 1. Live OS drives (local + currently mounted network drives)
            try
            {
                foreach (var drv in DriveInfo.GetDrives())
                {
                    try
                    {
                        if (drv.DriveType == DriveType.CDRom && !drv.IsReady) continue;
                        bool isNet = drv.DriveType == DriveType.Network;
                        string letter = drv.Name.Length > 0 ? char.ToUpperInvariant(drv.Name[0]).ToString() : "";
                        string? remote = isNet ? TryGetWNetConnection($"{letter}:") : null;
                        if (!string.IsNullOrWhiteSpace(remote))
                            seenRemotes.Add(remote.TrimEnd('\\'));

                        string label = isNet && !string.IsNullOrWhiteSpace(remote)
                            ? $"{letter}: ({remote})"
                            : $"{drv.Name.TrimEnd('\\')} ({drv.DriveType})";

                        if (seenPaths.Add(drv.Name))
                            roots.Add(new NetworkStorageRoot(label, drv.Name, letter, remote, isNet, drv.IsReady));
                    }
                    catch { }
                }
            }
            catch { }

            // 2. Native Win32 mpr.dll WNetOpenEnumW (connected + remembered SMB/network drives)
            foreach (var (local, remote) in EnumerateWNetDiskResources())
            {
                if (string.IsNullOrWhiteSpace(remote)) continue;
                var normalizedRemote = remote.TrimEnd('\\');
                var letter = !string.IsNullOrWhiteSpace(local) && char.IsLetter(local[0])
                    ? char.ToUpperInvariant(local[0]).ToString()
                    : null;

                var mounted = letter is not null && Directory.Exists($"{letter}:\\");
                var targetPath = mounted ? $"{letter}:\\" : normalizedRemote;

                if (seenRemotes.Contains(normalizedRemote) || !seenPaths.Add(targetPath))
                    continue;

                seenRemotes.Add(normalizedRemote);
                var label = letter is not null ? $"{letter}: ({normalizedRemote})" : normalizedRemote;
                roots.Add(new NetworkStorageRoot(label, targetPath, letter, normalizedRemote, IsNetwork: true, IsMountedInCurrentToken: mounted));
            }

            // 3. Native Win32 advapi32.dll HKCU\Network (crucial for UAC-elevated Administrator terminals!)
            foreach (var (letter, remote) in EnumerateRegistryMappedNetworkDrives())
            {
                var normalizedRemote = remote.TrimEnd('\\');
                var mounted = Directory.Exists($"{letter}:\\");
                var targetPath = mounted ? $"{letter}:\\" : normalizedRemote;

                if (seenRemotes.Contains(normalizedRemote) || !seenPaths.Add(targetPath))
                    continue;

                seenRemotes.Add(normalizedRemote);
                roots.Add(new NetworkStorageRoot($"{letter}: ({normalizedRemote})", targetPath, letter, normalizedRemote, IsNetwork: true, IsMountedInCurrentToken: mounted));
            }
        }
        else
        {
            if (Directory.Exists("/") && seenPaths.Add("/"))
                roots.Add(new NetworkStorageRoot("/ (Root Filesystem)", "/", null, null, IsNetwork: false, IsMountedInCurrentToken: true));

            var home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (!string.IsNullOrWhiteSpace(home) && Directory.Exists(home) && seenPaths.Add(home))
                roots.Add(new NetworkStorageRoot($"{home} (Home)", home, null, null, IsNetwork: false, IsMountedInCurrentToken: true));

            if (OperatingSystem.IsLinux() && File.Exists("/proc/mounts"))
            {
                try
                {
                    foreach (var line in File.ReadLines("/proc/mounts"))
                    {
                        var parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                        if (parts.Length < 3) continue;
                        var src = UnescapeMountPath(parts[0]);
                        var mp = UnescapeMountPath(parts[1]);
                        var fs = parts[2];
                        if (!NetworkFsTypes.Contains(fs)) continue;
                        if (seenPaths.Add(mp))
                            roots.Add(new NetworkStorageRoot($"{mp} ({fs}: {src})", mp, null, src, IsNetwork: true, IsMountedInCurrentToken: Directory.Exists(mp)));
                    }
                }
                catch { }
            }
            else if (OperatingSystem.IsMacOS() && Directory.Exists("/Volumes"))
            {
                try
                {
                    foreach (var vol in Directory.EnumerateDirectories("/Volumes"))
                    {
                        if (seenPaths.Add(vol))
                            roots.Add(new NetworkStorageRoot($"{Path.GetFileName(vol)} ({vol})", vol, null, null, IsNetwork: false, IsMountedInCurrentToken: true));
                    }
                }
                catch { }
            }
        }

        return roots;
    }

    /// <summary>Returns only discovered network / NAS storage roots (mapped drives + SMB/UNC shares + NFS/CIFS mounts).</summary>
    public static IReadOnlyList<NetworkStorageRoot> ListNetworkRoots() =>
        ListStorageRoots().Where(r => r.IsNetwork).ToList();

    /// <summary>
    /// Reads persistent mapped Windows network/NAS drives from HKCU\Network using native advapi32.dll.
    /// Finds mapped drives (e.g. N: -> \\nas\storage) even when UAC elevation hides drive letters.
    /// </summary>
    public static IReadOnlyList<(string DriveLetter, string RemotePath)> EnumerateRegistryMappedNetworkDrives()
    {
        var results = new List<(string DriveLetter, string RemotePath)>();
        if (!OperatingSystem.IsWindows()) return results;

        if (RegOpenKeyExW(HkeyCurrentUser, "Network", 0, KeyRead, out IntPtr netKey) != 0)
            return results;

        try
        {
            var nameBuf = new char[64];
            for (uint idx = 0; ; idx++)
            {
                uint nameLen = (uint)nameBuf.Length;
                int rc = RegEnumKeyExW(netKey, idx, nameBuf, ref nameLen, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero, IntPtr.Zero);
                if (rc != 0) break;

                var letter = new string(nameBuf, 0, (int)nameLen).Trim();
                if (letter.Length != 1 || !char.IsLetter(letter[0])) continue;

                if (RegOpenKeyExW(netKey, letter, 0, KeyRead, out IntPtr driveKey) != 0) continue;
                try
                {
                    uint dataLen = 0;
                    if (RegQueryValueExW(driveKey, "RemotePath", IntPtr.Zero, out uint valType, null, ref dataLen) == 0 &&
                        (valType == RegSz || valType == RegExpandSz) && dataLen >= 2 && dataLen <= 8192)
                    {
                        var buf = new byte[dataLen];
                        if (RegQueryValueExW(driveKey, "RemotePath", IntPtr.Zero, out valType, buf, ref dataLen) == 0)
                        {
                            var remote = Encoding.Unicode.GetString(buf, 0, (int)dataLen).TrimEnd('\0').Trim();
                            if (!string.IsNullOrWhiteSpace(remote))
                                results.Add((letter.ToUpperInvariant(), remote));
                        }
                    }
                }
                finally
                {
                    RegCloseKey(driveKey);
                }
            }
        }
        finally
        {
            RegCloseKey(netKey);
        }

        return results;
    }

    /// <summary>Enumerates active connected and remembered network disk resources via native mpr.dll WNetOpenEnumW.</summary>
    public static IReadOnlyList<(string? LocalName, string RemoteName)> EnumerateWNetDiskResources()
    {
        var results = new List<(string? LocalName, string RemoteName)>();
        if (!OperatingSystem.IsWindows()) return results;

        foreach (var scope in new[] { ResourceConnected, ResourceRemembered })
        {
            IntPtr hEnum = IntPtr.Zero;
            IntPtr buf = IntPtr.Zero;
            try
            {
                if (WNetOpenEnumW(scope, ResourceTypeDisk, 0, IntPtr.Zero, out hEnum) != 0 || hEnum == IntPtr.Zero)
                    continue;

                const int bufSize = 16384;
                buf = Marshal.AllocHGlobal(bufSize);
                int structSize = Marshal.SizeOf<NETRESOURCE>();

                while (results.Count < 64)
                {
                    int count = -1;
                    int size = bufSize;
                    int rc = WNetEnumResourceW(hEnum, ref count, buf, ref size);
                    if (rc != 0 || count <= 0) break;

                    for (int i = 0; i < count && results.Count < 64; i++)
                    {
                        var nr = Marshal.PtrToStructure<NETRESOURCE>(IntPtr.Add(buf, i * structSize));
                        var local = nr.lpLocalName != IntPtr.Zero ? Marshal.PtrToStringUni(nr.lpLocalName)?.Trim() : null;
                        var remote = nr.lpRemoteName != IntPtr.Zero ? Marshal.PtrToStringUni(nr.lpRemoteName)?.Trim() : null;
                        if (string.IsNullOrWhiteSpace(remote) || !remote.StartsWith(@"\\", StringComparison.Ordinal))
                            continue;
                        if (remote.EndsWith("$", StringComparison.Ordinal))
                            continue; // skip administrative IPC$/C$ shares
                        results.Add((string.IsNullOrWhiteSpace(local) ? null : local, remote));
                    }
                }
            }
            catch { }
            finally
            {
                if (buf != IntPtr.Zero) Marshal.FreeHGlobal(buf);
                if (hEnum != IntPtr.Zero) try { WNetCloseEnum(hEnum); } catch { }
            }
        }

        return results;
    }

    private static string? TryGetWNetConnection(string localDriveNoSlash)
    {
        if (!OperatingSystem.IsWindows()) return null;
        try
        {
            int len = 1024;
            var buf = new char[len];
            int rc = WNetGetConnectionW(localDriveNoSlash, buf, ref len);
            if (rc == 0)
            {
                int nul = Array.IndexOf(buf, '\0');
                var s = nul >= 0 ? new string(buf, 0, nul) : new string(buf, 0, Math.Min(len, buf.Length));
                return string.IsNullOrWhiteSpace(s) ? null : s.Trim();
            }
        }
        catch { }
        return null;
    }

    private static string UnescapeMountPath(string raw) =>
        raw.Replace(@"\040", " ", StringComparison.Ordinal)
           .Replace(@"\011", "\t", StringComparison.Ordinal)
           .Replace(@"\012", "\n", StringComparison.Ordinal)
           .Replace(@"\134", "\\", StringComparison.Ordinal);

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct NETRESOURCE
    {
        public uint dwScope;
        public uint dwType;
        public uint dwDisplayType;
        public uint dwUsage;
        public IntPtr lpLocalName;
        public IntPtr lpRemoteName;
        public IntPtr lpComment;
        public IntPtr lpProvider;
    }

    [DllImport("mpr.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int WNetGetConnectionW(string lpLocalName, [Out] char[] lpRemoteName, ref int lpnLength);

    [DllImport("mpr.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int WNetOpenEnumW(uint dwScope, uint dwType, uint dwUsage, IntPtr lpNetResource, out IntPtr lphEnum);

    [DllImport("mpr.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
    private static extern int WNetEnumResourceW(IntPtr hEnum, ref int lpcCount, IntPtr lpBuffer, ref int lpBufferSize);

    [DllImport("mpr.dll", ExactSpelling = true)]
    private static extern int WNetCloseEnum(IntPtr hEnum);

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode)]
    private static extern int RegOpenKeyExW(IntPtr hKey, string lpSubKey, uint ulOptions, uint samDesired, out IntPtr phkResult);

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode)]
    private static extern int RegEnumKeyExW(IntPtr hKey, uint dwIndex, char[] lpName, ref uint lpcchName, IntPtr lpReserved, IntPtr lpClass, IntPtr lpcchClass, IntPtr lpftLastWriteTime);

    [DllImport("advapi32.dll", CharSet = CharSet.Unicode)]
    private static extern int RegQueryValueExW(IntPtr hKey, string lpValueName, IntPtr lpReserved, out uint lpType, byte[]? lpData, ref uint lpcbData);

    [DllImport("advapi32.dll")]
    private static extern int RegCloseKey(IntPtr hKey);
}
