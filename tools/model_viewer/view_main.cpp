// view_main.cpp — entry point for tools/model_viewer/view_model.cpp.
// Self-contained SDL3 + OpenGL viewer: parse args, run viewer loop.
#include "view_model.hpp"
#include <cstdlib>
#include <iostream>
#include <cstring>

int main(int argc, char** argv)
{
    // Parse args: --viewer (flag), --data <assetdir>, --cache <cachedir>,
    // --verbose/-v (per-texture/mesh/frame logging), --mesh (start in mesh mode),
    // --frames N (auto-exit after N frames), --screenshot <file.ppm>
    // (render --frames frames, default 60, save PPM + non-background stats, exit).
    const char* assetDir = "assets/pbr/cars";
    const char* cacheDir = "";
    const char* screenshot = "";
    bool verbose = false, meshMode = false;
    int maxFrames = 0;
    int modelIndex = -1;
    for (int i = 1; i < argc; i++) {
        const char* arg = argv[i];
        if (!strcmp(arg, "--viewer")) {
            // flag only
        } else if (!strcmp(arg, "--data")) {
            if (i + 1 < argc) { assetDir = argv[++i]; }
        } else if (!strcmp(arg, "--cache")) {
            if (i + 1 < argc) { cacheDir = argv[++i]; }
        } else if (!strcmp(arg, "--verbose") || !strcmp(arg, "-v")) {
            verbose = true;
        } else if (!strcmp(arg, "--mesh")) {
            meshMode = true;
        } else if (!strcmp(arg, "--frames")) {
            if (i + 1 < argc) { maxFrames = std::atoi(argv[++i]); }
        } else if (!strcmp(arg, "--screenshot")) {
            if (i + 1 < argc) { screenshot = argv[++i]; }
        } else if (!strcmp(arg, "--model")) {
            if (i + 1 < argc) { modelIndex = std::atoi(argv[++i]); }
        } else if (!strcmp(arg, "--help") || !strcmp(arg, "-h")) {
            std::cout << "Usage: reG2-viewer [--viewer] [--data <asset-dir>] [--cache <cachedir>]\n"
                         "                     [--verbose] [--mesh] [--frames N] [--screenshot <file.ppm>]\n"
                         "                     [--model N]  (keys: Left/Right/PageUp/PageDown switch model, B toggles mesh)"
                      << std::endl;
            return 0;
        }
    }

    ViewerState vs;
    vs.viewW = 1280; vs.viewH = 720;
    vs.cacheDir = cacheDir ? cacheDir : "";
    vs.verbose = verbose;
    if (screenshot && *screenshot) {
        vs.screenshotPath = screenshot;
        if (maxFrames <= 0) maxFrames = 60;
    }
    vs.maxFrames = maxFrames;

    std::cout << "[Viewer] Using assets: " << assetDir << std::endl;
    if (cacheDir && *cacheDir) {
        std::cout << "[Viewer] Using cache: " << cacheDir << std::endl;
    }
    if (!InitViewer(vs, assetDir, vs.cacheDir.c_str())) {
        std::cerr << "[Viewer] Init failed." << std::endl;
        return 1;
    }
    if (modelIndex >= 0 && modelIndex < (int)vs.models.size() && modelIndex != vs.selectedModel) {
        vs.selectedModel = modelIndex;
        ReloadMeshForSelected(vs);
    }
    if (meshMode) vs.billboardMode = false;

    SDL_Event e;
    while (vs.running) {
        while (SDL_PollEvent(&e)) {
            HandleEvent(vs, e);
        }
        RenderFrame(vs);
        SDL_GL_SwapWindow(vs.window);
    }

    ShutdownViewer(vs);
    return 0;
}
