// viewer.hpp — GTA2 PBR model viewer: SDL3 + OpenGL 3.3 core, reused from port/renderer patterns.
// Loads generated PBR assets (heightmap/normalmap/roughness/metalness/material.json)
// from assets/pbr/cars/<model>/, renders billboard vs heightfield-displaced car,
// orbit camera 45° down, light cycling, keyboard navigation.
#pragma once

#include <SDL3/SDL.h>
#include <vector>
#include <string>
#include <map>
#include <cmath>

// Resolve to port/khronos headers if used inside reG2 build tree; else fall back to system GL.
#define GL_GLEXT_PROTOTYPES 1
#ifdef RE_G2_BUILD_TREE
#  include "port/renderer/khronos/GL/glcorearb.h"
#  include "port/renderer/khronos/KHR/khrplatform.h"
#else
#  include <GL/glcorearb.h>
#endif

// Minimal vector/matrix math inline, no external deps.
struct Vec3 { float x, y, z; };
struct Mat4 { float m[16]; };

// Matrices helpers
Mat4 Perspective(float fovY, float aspect, float nearZ, float farZ);
Mat4 LookAt(const Vec3& eye, const Vec3& center, const Vec3& up);

// A loaded PBR model asset set.
struct ModelAsset
{
    std::string name;          // car_01 etc.
    GLuint albedo = 0;         // RGBA8 base sprite
    GLuint heightmap = 0;      // R8 height
    GLuint normalmap = 0;      // RG8 normals
    GLuint roughness = 0;      // R8
    GLuint metalness = 0;      // R8
    float roughnessVal = 0.3f; // material defaults
    float metalnessVal = 1.0f;
    int width = 0, height = 0;
};

// RMSH minimal model mesh: positions, normals, texcoords, index buffer.
struct ModelMesh
{
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint ebo = 0;
    GLuint indexCount = 0;    // number of indices
    bool loaded = false;
};

// A camera orbiting a target at fixed distance.
struct Camera
{
    float yaw = 0.0f;      // radians around Y (horizontal)
    float pitch = 1.25f;   // radians above horizon (steep top-down orbit, like the game view;
                           // a low pitch makes the flat top-down car read as rolled on its side)
    float dist = 6.0f;     // distance from target
    Vec3 target = {0, 0, 0};

    Vec3 eye() const
    {
        float cp = std::cosf(pitch), sp = std::sinf(pitch);
        float cy = std::cosf(yaw), sy = std::sinf(yaw);
        return {target.x + dist * cp * sy, target.y + dist * sp, target.z + dist * cp * cy};
    }
};

// A light source circling at a different rhythm.
struct Light
{
    float yaw = 0.0f;      // radians around Y
    float radius = 8.0f;   // circle radius around car
    float height = 4.0f;   // height above ground
    Vec3 position() const
    {
        return {radius * std::sinf(yaw), height, radius * std::cosf(yaw)};
    }
    Vec3 color = {1.0f, 1.0f, 0.9f};
    float intensity = 1.0f;
};

// Viewer state (holds everything between frames).
struct ViewerState
{
    SDL_Window* window = nullptr;
    SDL_GLContext glContext = nullptr;
    int viewW = 1280, viewH = 720;

    bool running = true;
    bool billboardMode = true;   // false = heightfield-displaced 3D model
    int selectedModel = 0;

    // Cache dir with generated .bin/.glb models (e.g. ~/.cache/reG2/models)
    std::string cacheDir;

    Camera camera;
    Light light;

    std::vector<ModelAsset> models;
    GLuint shader = 0;           // compiled + linked program
    GLuint vao = 0, vbo = 0, ebo = 0;

    // RMSH model mesh (for 3D model mode)
    ModelMesh mesh;
    std::string meshPath;       // path to the model's .bin

    // shader uniform locations
    GLint uMVP = -1, uModel = -1;
    GLint uAlbedo = -1, uHeightmap = -1, uNormalmap = -1, uRoughness = -1, uMetalness = -1;
    GLint uLightPos = -1, uLightCol = -1, uLightIntensity = -1;
    GLint uMode3D = -1;          // 0 billboard, 1 heightfield
    GLint uHeightScale = -1;     // heightmap multiplier
    // Uniform locations in the 3D-model program (locations are per-program).
    GLint uAlbedo3D = -1, uNormalmap3D = -1, uRoughness3D = -1, uMetalness3D = -1;
    GLint uMVP3D = -1;
    GLint uLightPos3D = -1, uLightCol3D = -1, uLightIntensity3D = -1;

    // 3D model shader program (for RMSH .bin meshes)
    GLuint shader3D = 0;

    // time
    double lastTime = 0.0;
    double elapsed = 0.0;

    // diagnostics / self-test (CLI: --verbose, --frames, --screenshot)
    bool verbose = false;
    int frames = 0;                 // frames rendered since start
    int maxFrames = 0;              // 0 = run until quit; >0 = auto-exit after N frames
    std::string screenshotPath;     // if non-empty, capture a PPM when maxFrames is hit
    int lastTris = 0;               // triangles drawn by the last RenderFrame
};

// Function declarations (implemented in view_model.cpp)
bool InitViewer(ViewerState&, const char* assetDir, const char* cacheDir);
void ShutdownViewer(ViewerState&);
bool LoadModels(ViewerState&, const char* assetDir);
ModelAsset LoadModelAssets(const char* dir);
GLuint UploadPNGFromFile(const char* path, GLenum internalFormat, GLenum format, GLenum type);
GLuint CompileShader(GLenum type, const char* src);
GLuint LinkProgram(GLuint vs, GLuint fs);
void RenderFrame(ViewerState&);
void CaptureScreenshot(ViewerState&, const char* path);
void ReloadMeshForSelected(ViewerState&); // (re)load RMSH mesh for selectedModel from cacheDir
void HandleEvent(ViewerState&, const SDL_Event& e);
bool LoadRMSHModel(ViewerState&, const char* path);
