// Headless test: verify PortPng::Decode can load all PBR assets without a GL context.
#include "port/src/png.hpp"
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

int main()
{
    namespace fs = std::filesystem;
    const fs::path dir("assets/pbr/cars/test_car_01");
    int ok = 0, fail = 0;
    for (auto& p : fs::directory_iterator(dir)) {
        if (!p.path().extension().string().compare(".png")) {
            auto f = std::fopen(p.path().c_str(), "rb");
            if (!f) { fail++; std::printf("FAIL(open): %s\n", p.path().c_str()); continue; }
            std::fseek(f, 0, SEEK_END); long sz = std::ftell(f); std::fseek(f, 0, SEEK_SET);
            std::vector<unsigned char> buf(sz);
            std::fread(buf.data(), 1, sz, f);
            std::fclose(f);
            std::vector<unsigned int> rgba; int w=0,h=0;
            if (PortPng::Decode(buf.data(), buf.size(), &rgba, &w, &h) && w>0 && h>0) {
                ok++;
                std::printf("OK(%dx%d): %s\n", w, h, p.path().filename().c_str());
            } else {
                fail++;
                std::printf("FAIL(decode): %s\n", p.path().filename().c_str());
            }
        }
    }
    std::printf("Loaded %d/%d PBR textures OK\n", ok, ok+fail);
    return fail ? 1 : 0;
}
