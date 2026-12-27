; Inno Setup 6 Installer Script for v-Lap V1.1 (Windows x64)
; Supports seamless in-place upgrades via In-App GitHub Auto-Updater (/SP- /CLOSEAPPLICATIONS /RESTARTAPPLICATIONS)
#define MyAppName "v-Lap"
#define MyAppVersion "1.1.1"
#define MyAppDisplay "v-Lap V1.1.1"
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
OutputBaseFilename=v-Lap_V1.1.1_Setup_Windows_x64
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
Name: "desktopicon"; Description: "Create a Desktop shortcut for v-Lap V1.1.1"; GroupDescription: "Additional shortcuts:"

[Files]
Source: "..\dist\v-Lap\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppDisplay}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppDisplay}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppDisplay}"; Flags: nowait postinstall skipifsilent
