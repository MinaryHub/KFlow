; Inno Setup installer script for KFlow (Windows x64)
[Setup]
AppName=KFlow
AppVersion=0.1.0
AppPublisher=MinaryHub
DefaultDirName={autopf}\KFlow
DefaultGroupName=KFlow
OutputDir=..\dist
OutputBaseFilename=kflow-0.1.0-windows-x64-setup
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest

[Files]
Source: "..\target\x86_64-pc-windows-msvc\release\kflow.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\target\x86_64-pc-windows-msvc\release\kflow-mcp.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\target\x86_64-pc-windows-msvc\release\kflowc.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE-MIT"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE-APACHE"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\KFlow — 3D 열·유체 시뮬레이터"; Filename: "{app}\kflow.exe"
Name: "{autodesktop}\KFlow"; Filename: "{app}\kflow.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "바탕 화면에 바로 가기 만들기"; GroupDescription: "추가 옵션:"

[Run]
Filename: "{app}\kflow.exe"; Description: "KFlow 지금 실행"; Flags: nowait postinstall skipifsilent
