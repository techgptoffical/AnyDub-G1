Unicode True
RequestExecutionLevel user
SetCompressor zlib

!include "MUI2.nsh"
!include "WinVer.nsh"
!include "x64.nsh"

!ifndef INSTALL_ID
  !define INSTALL_ID "AnyDub G-1"
!endif
!define UNINSTALL_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\${INSTALL_ID}"

Name "AnyDub G-1"
Caption "AnyDub G-1 Development Preview"
OutFile "${OUTPUT_EXE}"
InstallDir "$LOCALAPPDATA\Programs\${INSTALL_ID}"
InstallDirRegKey HKCU "${UNINSTALL_KEY}" "InstallLocation"
VIProductVersion "0.1.0.0"
VIAddVersionKey "ProductName" "AnyDub G-1"
VIAddVersionKey "FileDescription" "AnyDub G-1 Development Preview Installer"
VIAddVersionKey "CompanyName" "TECH GPT"
VIAddVersionKey "FileVersion" "0.1.0"
VIAddVersionKey "LegalCopyright" "TECH GPT"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_ICONSTOP "AnyDub G-1 requires 64-bit Windows 11." /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
  SetRegView 64
  ${IfNot} ${AtLeastWin11}
    MessageBox MB_ICONSTOP "AnyDub G-1 requires Windows 11." /SD IDOK
    SetErrorLevel 1
    Abort
  ${EndIf}
FunctionEnd

Section "AnyDub G-1"
  SetShellVarContext current
  SetOutPath "$INSTDIR"
  File /r "${PAYLOAD_DIR}\*"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  CreateDirectory "$SMPROGRAMS\${INSTALL_ID}"
  CreateShortcut "$SMPROGRAMS\${INSTALL_ID}\AnyDub G-1.lnk" "$INSTDIR\Start AnyDub.cmd" "/installed"
  CreateShortcut "$SMPROGRAMS\${INSTALL_ID}\Set up offline preview.lnk" "$INSTDIR\Setup AnyDub.cmd"
  CreateShortcut "$SMPROGRAMS\${INSTALL_ID}\Installation guide.lnk" "$INSTDIR\INSTALL.md"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "${INSTALL_ID} Development Preview"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "0.1.0"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "Publisher" "TECH GPT"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  SetRegView 64
  SetShellVarContext current
  !include "${UNINSTALL_FILES}"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
  Delete "$SMPROGRAMS\${INSTALL_ID}\AnyDub G-1.lnk"
  Delete "$SMPROGRAMS\${INSTALL_ID}\Set up offline preview.lnk"
  Delete "$SMPROGRAMS\${INSTALL_ID}\Installation guide.lnk"
  RMDir "$SMPROGRAMS\${INSTALL_ID}"
  DeleteRegKey HKCU "${UNINSTALL_KEY}"
SectionEnd
