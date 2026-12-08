// view_main.cpp — entry point for tools/model_viewer/view_model.cpp.
// Self-contained SDL3 + OpenGL viewer: parse args, run viewer loop.
#include "view_model.hpp"
#include <iostream>
#include <cstring>

int main(int argc, char** argv)
{
    // Parse args: accept --viewer flag, optionally --data <assetdir> and --cache <cachedir>
    const char* assetDir = "assets/pbr/cars";
    const char* cacheDir = "";
    for (int i = 1; i < argc; i++) {
        const char* arg = argv[i];
        if (!strcmp(arg, "--viewer")) {
            // flag only
        } else if (!strcmp(arg, "--data")) {
            if (i + 1 < argc) { assetDir = argv[++i]; }
        } else if (!strcmp(arg, "--cache")) {
            if (i + 1 < argc) { cacheDir = argv[++i]; }
        } else if (!strcmp(arg, "--help") || !strcmp(arg, "-h")) {
            std::cout << "Usage: reG2-viewer [--viewer] [--data <asset-dir>] [--cache <cachedir>]" << std::endl;
            return 0;
        }
    }

    ViewerState vs;
    vs.viewW = 1280; vs.viewH = 720;
    vs.cacheDir = cacheDir ? cacheDir : "";

    std::cout << "[Viewer] Using assets: " << assetDir << std::endl;
    if (cacheDir && *cacheDir) {
        std::cout << "[Viewer] Using cache: " << cacheDir << std::endl;
    }
    if (!InitViewer(vs, assetDir, vs.cacheDir.c_str())) {
        std::cerr << "[Viewer] Init failed." << std::endl;
        return 1;
    }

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
