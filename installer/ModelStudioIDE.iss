#ifndef AppVersion
  #define AppVersion "2.0.0"
#endif

#define AppName "ModelStudio IDE"
#define AppPublisher "ash-forge / Barrer Software"
#define AppURL "https://github.com/ash-forge/model-studio-ide"
#define AppExeName "ModelStudio.App.exe"
#define AppIdRegKey "{C4D72F91-5A18-4E63-9B2A-71F6D482E0C9}_is1"

[Setup]
AppId={{C4D72F91-5A18-4E63-9B2A-71F6D482E0C9}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}/issues
AppUpdatesURL={#AppURL}/releases
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
AllowNoIcons=yes
LicenseFile=..\LICENSE
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
UsePreviousAppDir=yes
UsePreviousTasks=yes
UsePreviousPrivileges=yes
DisableDirPage=auto
DirExistsWarning=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=ModelStudio-IDE-v{#AppVersion}-win-x64-Setup
UninstallDisplayIcon={app}\{#AppExeName}
UninstallDisplayName={#AppName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=force
CloseApplicationsFilter=*.exe
RestartApplications=no
DisableProgramGroupPage=yes
VersionInfoVersion={#AppVersion}.0
VersionInfoProductName={#AppName}
VersionInfoCompany={#AppPublisher}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\publish\win-x64\{#AppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
var
  InstalledVersion: string;
  IsExistingInstall: Boolean;

function InitializeSetup(): Boolean;
var
  RegPath: string;
begin
  RegPath := 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{#AppIdRegKey}';
  IsExistingInstall :=
    RegQueryStringValue(HKCU, RegPath, 'DisplayVersion', InstalledVersion) or
    RegQueryStringValue(HKLM, RegPath, 'DisplayVersion', InstalledVersion);
  Result := True;
end;

function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := False;
  if IsExistingInstall then
  begin
    if (PageID = wpLicense) or (PageID = wpSelectDir) or (PageID = wpSelectTasks) then
      Result := True;
  end;
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if IsExistingInstall and (CurPageID = wpReady) then
  begin
    WizardForm.PageNameLabel.Caption := 'Ready to Update';
    if InstalledVersion <> '' then
      WizardForm.PageDescriptionLabel.Caption :=
        'Updating {#AppName} from v' + InstalledVersion + ' to v{#AppVersion}. Your models and projects are preserved.'
    else
      WizardForm.PageDescriptionLabel.Caption :=
        'Updating {#AppName} to v{#AppVersion}. Your models and projects are preserved.';
    WizardForm.NextButton.Caption := '&Update';
  end;
end;
