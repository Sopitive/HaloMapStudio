// dllmain.cpp (HaloMapStudioDLL)
// =============================================================================
// DLL entry point.
//
// HaloMapStudioDLL is a pure map parser: the ZH_* exports (MapCacheCommon,
// MapBitmapParser, MapModelParser, MapBspParser, the *Walker / *Parser TUs)
// decode .map files for the viewer and nothing here touches a running game.
// The parsers need no setup, so the entry point only logs attach/detach and
// closes the log file on unload.
// =============================================================================

#include "pch.h"
#include <windows.h>

extern "C" void ZH_Logf(const char* fmt, ...);
extern "C" void ZH_Logf_Shutdown();

BOOL APIENTRY DllMain(HMODULE hModule, DWORD reason, LPVOID)
{
    switch (reason) {
    case DLL_PROCESS_ATTACH:
        DisableThreadLibraryCalls(hModule);
        ZH_Logf("[HaloMapStudioDLL] DLL_PROCESS_ATTACH\n");
        break;

    case DLL_PROCESS_DETACH:
        ZH_Logf("[HaloMapStudioDLL] DLL_PROCESS_DETACH\n");
        ZH_Logf_Shutdown();
        break;
    }
    return TRUE;
}
