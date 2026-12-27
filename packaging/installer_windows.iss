; Inno Setup 6 Installer Script for v-Lap V1.2.0 (Windows x64)
; Supports seamless in-place upgrades via In-App GitHub Auto-Updater (/SP- /CLOSEAPPLICATIONS /RESTARTAPPLICATIONS)
; Automatically removes ALL older version shortcuts (Desktop & Start Menu) and replaces them with the new version shortcut!
#define MyAppName "v-Lap"
#define MyAppVersion "1.2.0"
#define MyAppDisplay "v-Lap V1.2.0"
#define MyAppPublisher "v-Lap Studio (Open-Source)"
#define MyAppExeName "v-Lap.exe"

[Setup]
AppId={{7F6A9C31-42C8-4E91-9A2B-110VLAP01100}
AppName={#MyAppDisplay}
AppVersion={#MyAppVersion}
AppVerName={#MyAppDisplay} ({#MyAppVersion})
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\v-Lap
DefaultGroupName={#MyAppDisplay}
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
OutputDir=..\release
OutputBaseFilename=v-Lap_V1.2.0_Setup_Windows_x64
SetupIconFile=..\assets\vlap_icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/fast
SolidCompression=no
DiskSpanning=yes
DiskSliceSize=1900000000
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
CloseApplications=yes
RestartApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a Desktop shortcut for {#MyAppDisplay} (auto-replaces old shortcuts)"; GroupDescription: "Additional shortcuts:"

[InstallDelete]
; Automatically remove ANY older version shortcuts (e.g. v-Lap V1.1, v-Lap V1.1.1, VideoPickLab) before creating the new version shortcut
Type: files; Name: "{autodesktop}\v-Lap*.lnk"
Type: files; Name: "{userdesktop}\v-Lap*.lnk"
Type: files; Name: "{commondesktop}\v-Lap*.lnk"
Type: files; Name: "{autodesktop}\VideoPickLab*.lnk"
Type: files; Name: "{userdesktop}\VideoPickLab*.lnk"
Type: files; Name: "{commondesktop}\VideoPickLab*.lnk"
Type: files; Name: "{autoprograms}\v-Lap*.lnk"
Type: files; Name: "{userprograms}\v-Lap*.lnk"
Type: files; Name: "{commonprograms}\v-Lap*.lnk"
Type: filesandordirs; Name: "{autoprograms}\v-Lap*"
Type: filesandordirs; Name: "{userprograms}\v-Lap*"
Type: filesandordirs; Name: "{commonprograms}\v-Lap*"

[Files]
Source: "..\dist\v-Lap\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppDisplay}"; Filename: "{app}\{#MyAppExeName}"; Comment: "{#MyAppDisplay} — Local AI Video & Photo Studio"
Name: "{autodesktop}\{#MyAppDisplay}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon; Comment: "{#MyAppDisplay} — Local AI Video & Photo Studio"

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppDisplay}"; Flags: nowait postinstall skipifsilent

[Code]
procedure SHChangeNotify(wEventId: LongInt; uFlags: Cardinal; dwItem1: LongInt; dwItem2: LongInt);
  external 'SHChangeNotify@shell32.dll stdcall';

procedure RemoveMatchingLinks(const DirPath, Pattern: string);
var
  FindRec: TFindRec;
  FullPath: string;
begin
  if DirPath = '' then
    Exit;
  if FindFirst(AddBackslash(DirPath) + Pattern, FindRec) then
  begin
    try
      repeat
        if (FindRec.Attributes and FILE_ATTRIBUTE_DIRECTORY) = 0 then
        begin
          FullPath := AddBackslash(DirPath) + FindRec.Name;
          DeleteFile(FullPath);
        end;
      until not FindNext(FindRec);
    finally
      FindClose(FindRec);
    end;
  end;
end;

procedure CleanupOldVlapShortcuts();
var
  OneDriveDesktop: string;
begin
  RemoveMatchingLinks(ExpandConstant('{autodesktop}'), 'v-Lap*.lnk');
  RemoveMatchingLinks(ExpandConstant('{userdesktop}'), 'v-Lap*.lnk');
  RemoveMatchingLinks(ExpandConstant('{commondesktop}'), 'v-Lap*.lnk');
  RemoveMatchingLinks(ExpandConstant('{autoprograms}'), 'v-Lap*.lnk');
  RemoveMatchingLinks(ExpandConstant('{userprograms}'), 'v-Lap*.lnk');
  RemoveMatchingLinks(ExpandConstant('{commonprograms}'), 'v-Lap*.lnk');

  { Also clean OneDrive-synced Desktop if user has both local and OneDrive Desktop folders }
  OneDriveDesktop := GetEnv('OneDrive');
  if OneDriveDesktop <> '' then
  begin
    RemoveMatchingLinks(AddBackslash(OneDriveDesktop) + 'Desktop', 'v-Lap*.lnk');
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then
  begin
    CleanupOldVlapShortcuts();
  end
  else if CurStep = ssPostInstall then
  begin
    { Refresh Windows Desktop / Explorer icon cache immediately so the new version shortcut appears cleanly }
    SHChangeNotify($08000000, $0000, 0, 0);
  end;
end;
