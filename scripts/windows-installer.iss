; KFlow Windows x86_64 Setup Installer (Inno Setup 6)
;
; Builds `dist\kflow-<VER>-windows-x86_64-setup.exe`.
; Installs per-user (%LOCALAPPDATA%\Programs\KFlow) by default (no UAC prompt required
; and full write access for KFlow's built-in automatic background updater), while allowing
; administrators to choose all-users installation via the setup dialog.

#ifndef MyAppVersion
  #define MyAppVersion "0.9.0"
#endif
#ifndef StageDir
  #define StageDir "..\stage\kflow-0.9.0"
#endif
#ifndef OutputDir
  #define OutputDir "..\dist"
#endif

[Setup]
AppId={{B4E7E1C8-5D3A-4E62-9A71-7F8D6C3E2A91}
AppName=KFlow
AppVersion={#MyAppVersion}
AppVerName=KFlow {#MyAppVersion}
AppPublisher=MinaryHub
AppPublisherURL=https://github.com/MinaryHub/KFlow
AppSupportURL=https://github.com/MinaryHub/KFlow/issues
AppUpdatesURL=https://github.com/MinaryHub/KFlow/releases
DefaultDirName={autopf}\KFlow
DefaultGroupName=KFlow
DisableProgramGroupPage=yes
AllowNoIcons=yes
LicenseFile=..\LICENSE-MIT
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
OutputDir={#OutputDir}
OutputBaseFilename=kflow-{#MyAppVersion}-windows-x86_64-setup
SetupIconFile=..\assets\icons\kflow.ico
UninstallDisplayIcon={app}\kflow.exe
UninstallDisplayName=KFlow
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ChangesAssociations=yes
ChangesEnvironment=yes
CloseApplications=yes
RestartApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
#ifdef HasKorean
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"
#endif

[CustomMessages]
english.AssocKflow=Associate .kflow project files with KFlow
english.FileAssocGroup=File Associations:
english.AddToPath=Add KFlow CLI tools (kflowc, kflow-mcp) to user PATH
english.DevToolsGroup=Developer Tools:
#ifdef HasKorean
korean.AssocKflow=.kflow 프로젝트 파일을 KFlow와 연결
korean.FileAssocGroup=파일 연결:
korean.AddToPath=KFlow CLI 도구(kflowc, kflow-mcp)를 사용자 PATH에 추가
korean.DevToolsGroup=개발자 도구:
#endif

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "assoc_kflow"; Description: "{cm:AssocKflow}"; GroupDescription: "{cm:FileAssocGroup}"
Name: "addtopath"; Description: "{cm:AddToPath}"; GroupDescription: "{cm:DevToolsGroup}"

[Files]
Source: "{#StageDir}\kflow.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\kflowc.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\kflow-mcp.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\kflow.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\LICENSE-MIT"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\LICENSE-APACHE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\KFlow"; Filename: "{app}\kflow.exe"; IconFilename: "{app}\kflow.ico"; Comment: "KFlow 3D Fluid Dynamics (CFD) Simulator"
Name: "{autodesktop}\KFlow"; Filename: "{app}\kflow.exe"; IconFilename: "{app}\kflow.ico"; Comment: "KFlow 3D Fluid Dynamics (CFD) Simulator"; Tasks: desktopicon

[Registry]
; Associate `.kflow` CFD project files with KFlow (works for both per-user HKCU and all-users HKLM via HKA)
Root: HKA; Subkey: "Software\Classes\.kflow\OpenWithProgids"; ValueType: string; ValueName: "KFlow.Project"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assoc_kflow
Root: HKA; Subkey: "Software\Classes\KFlow.Project"; ValueType: string; ValueName: ""; ValueData: "KFlow CFD Project"; Flags: uninsdeletekey; Tasks: assoc_kflow
Root: HKA; Subkey: "Software\Classes\KFlow.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\kflow.ico,0"; Tasks: assoc_kflow
Root: HKA; Subkey: "Software\Classes\KFlow.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\kflow.exe"" ""%1"""; Tasks: assoc_kflow
Root: HKA; Subkey: "Software\Classes\Applications\kflow.exe\SupportedTypes"; ValueType: string; ValueName: ".kflow"; ValueData: ""; Tasks: assoc_kflow

; Optional user PATH registration for `kflowc` and `kflow-mcp`
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Check: NeedsAddPath(ExpandConstant('{app}')); Tasks: addtopath

[Run]
Filename: "{app}\kflow.exe"; Description: "{cm:LaunchProgram,KFlow}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: files; Name: "{app}\kflow.exe.old"
Type: files; Name: "{app}\kflowc.exe.old"
Type: files; Name: "{app}\kflow-mcp.exe.old"

[Code]
function NeedsAddPath(Param: string): boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + UpperCase(Param) + ';', ';' + UpperCase(OrigPath) + ';') = 0;
end;
