// view_model.cpp — GTA2 PBR model viewer implementation.
// Uses SDL3 + OpenGL 3.3 core. Reuses port/renderer patterns where possible.
// Self-contained for cross-platform build.
#include "view_model.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <algorithm>
#include <cmath>

// --- Math helpers (defined once) ---

static bool gVerbose = false; // mirrors ViewerState::verbose for free helpers below

Mat4 Perspective(float fovY, float aspect, float nearZ, float farZ)
{
    Mat4 r{}; float f = 1.0f / std::tanf(fovY * 0.5f);
    r.m[0]  = f / aspect; r.m[5]  = f; r.m[10] = (farZ + nearZ) / (nearZ - farZ); r.m[11] = -1.0f;
    r.m[14] = (2.0f * farZ * nearZ) / (nearZ - farZ);
    return r;
}

Mat4 LookAt(const Vec3& eye, const Vec3& center, const Vec3& up)
{
    Mat4 r{};
    Vec3 f = {center.x - eye.x, center.y - eye.y, center.z - eye.z};
    float fl = std::sqrtf(f.x*f.x + f.y*f.y + f.z*f.z); if (fl > 1e-6f) { f.x/=fl; f.y/=fl; f.z/=fl; }
    Vec3 s = {f.y*up.z - f.z*up.y, f.z*up.x - f.x*up.z, f.x*up.y - f.y*up.x};
    float sl = std::sqrtf(s.x*s.x + s.y*s.y + s.z*s.z); if (sl > 1e-6f) { s.x/=sl; s.y/=sl; s.z/=sl; }
    Vec3 u = {s.y*f.z - s.z*f.y, s.z*f.x - s.x*f.z, s.x*f.y - s.y*f.x};
    r.m[0]=s.x; r.m[4]=s.y; r.m[8]=s.z; r.m[12]=-(s.x*eye.x + s.y*eye.y + s.z*eye.z);
    r.m[1]=u.x; r.m[5]=u.y; r.m[9]=u.z; r.m[13]=-(u.x*eye.x + u.y*eye.y + u.z*eye.z);
    r.m[2]=-f.x; r.m[6]=-f.y; r.m[10]=-f.z; r.m[14]=(f.x*eye.x + f.y*eye.y + f.z*eye.z); // z_cam = -f.(p-eye): +f.eye
    r.m[3]=0; r.m[7]=0; r.m[11]=0; r.m[15]=1;
    return r;
}

Mat4 Mul(const Mat4& a, const Mat4& b)
{
    Mat4 r{};
    for (int c=0;c<4;c++) for (int r0=0;r0<4;r0++) {
        r.m[c*4+r0] = a.m[r0]*b.m[c*4+0] + a.m[r0+4]*b.m[c*4+1] + a.m[r0+8]*b.m[c*4+2] + a.m[r0+12]*b.m[c*4+3];
    }
    return r;
}

Vec3 Mul(const Mat4& m, const Vec3& v)
{
    float x = m.m[0]*v.x + m.m[4]*v.y + m.m[8]*v.z + m.m[12];
    float y = m.m[1]*v.x + m.m[5]*v.y + m.m[9]*v.z + m.m[13];
    float z = m.m[2]*v.x + m.m[6]*v.y + m.m[10]*v.z + m.m[14];
    float w = m.m[3]*v.x + m.m[7]*v.y + m.m[11]*v.z + m.m[15];
    if (w != 0) { x/=w; y/=w; z/=w; }
    return {x,y,z};
}

// --- PNG loading via PortPng (decode to RGBA u32 array) ---
#include "../../port/src/png.hpp"

static std::vector<unsigned char> ReadFile(const char* path)
{
    std::vector<unsigned char> data;
    FILE* f = std::fopen(path, "rb");
    if (!f) return data;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    data.resize(sz);
    std::fread(data.data(), 1, sz, f);
    std::fclose(f);
    return data;
}

GLuint UploadPNGFromFile(const char* path, GLenum internalFormat, GLenum format, GLenum type)
{
    std::vector<unsigned char> file = ReadFile(path);
    if (file.empty()) { std::fprintf(stderr, "Failed to read %s\n", path); return 0; }
    std::vector<unsigned int> rgba;
    int w=0, h=0;
    if (!PortPng::Decode(file.data(), file.size(), &rgba, &w, &h) || w<=0 || h<=0) {
        std::fprintf(stderr, "Failed to decode %s\n", path);
        return 0;
    }
    if (gVerbose) std::printf("[verbose] tex %s %dx%d\n", path, w, h);
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    if (format == GL_RGBA) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
    } else if (format == GL_RG) {
        std::vector<unsigned char> rg(w*h*2, 0);
        for (int i=0;i<w*h;i++) {
            rg[i*2]   = (unsigned char)((rgba[i] >> 0) & 0xFF);  // r
            rg[i*2+1] = (unsigned char)((rgba[i] >> 8) & 0xFF);  // g
        }
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RG8, w, h, 0, GL_RG, GL_UNSIGNED_BYTE, rg.data());
    } else { // GL_RED
        std::vector<unsigned char> r(w*h, 0);
        for (int i=0;i<w*h;i++) r[i] = (unsigned char)((rgba[i] >> 0) & 0xFF);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, w, h, 0, GL_RED, GL_UNSIGNED_BYTE, r.data());
    }
    return tex;
}

// --- Shader compilation ---

GLuint CompileShader(GLenum type, const char* src)
{
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024]; glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Shader compile failed: %s\n", log);
        glDeleteShader(s); return 0;
    }
    return s;
}

GLuint LinkProgram(GLuint vs, GLuint fs)
{
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024]; glGetProgramInfoLog(p, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Link failed: %s\n", log);
        glDeleteProgram(p); return 0;
    }
    return p;
}

// --- Vertex / index data for a full-screen quad (NDC) ---
static const float gQuadVerts[] = {
    -1.0f, -1.0f, 0.0f,   0.0f, 1.0f,
     1.0f, -1.0f, 0.0f,   1.0f, 1.0f,
     1.0f,  1.0f, 0.0f,   1.0f, 0.0f,
    -1.0f,  1.0f, 0.0f,   0.0f, 0.0f,
};
static const unsigned short gQuadIdx[] = {0,1,2, 0,2,3};

// --- Model loading ---

ModelAsset LoadModelAssets(const char* dir)
{
    ModelAsset m{};
    m.name = std::filesystem::path(dir).filename().string();
    char path[512];

    // albedo: look for base sprite
    std::snprintf(path, sizeof(path), "%s/%s_albedo.png", dir, m.name.c_str());
    if (!std::filesystem::exists(path)) {
        for (auto& p : std::filesystem::directory_iterator(dir)) {
            std::string fn = p.path().filename().string();
            if (fn.ends_with(".png") && !fn.ends_with("_heightmap.png") &&
                !fn.ends_with("_normalmap.png") && !fn.ends_with("_roughness.png") &&
                !fn.ends_with("_metalness.png")) {
                m.albedo = UploadPNGFromFile(p.path().c_str(), GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
                break;
            }
        }
    } else {
        m.albedo = UploadPNGFromFile(path, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
    }

    std::snprintf(path, sizeof(path), "%s/%s_heightmap.png", dir, m.name.c_str());
    if (std::filesystem::exists(path)) m.heightmap = UploadPNGFromFile(path, GL_R8, GL_RED, GL_UNSIGNED_BYTE);

    std::snprintf(path, sizeof(path), "%s/%s_normalmap.png", dir, m.name.c_str());
    if (std::filesystem::exists(path)) m.normalmap = UploadPNGFromFile(path, GL_RG8, GL_RG, GL_UNSIGNED_BYTE);

    std::snprintf(path, sizeof(path), "%s/%s_roughness.png", dir, m.name.c_str());
    if (std::filesystem::exists(path)) m.roughness = UploadPNGFromFile(path, GL_R8, GL_RED, GL_UNSIGNED_BYTE);

    std::snprintf(path, sizeof(path), "%s/%s_metalness.png", dir, m.name.c_str());
    if (std::filesystem::exists(path)) m.metalness = UploadPNGFromFile(path, GL_R8, GL_RED, GL_UNSIGNED_BYTE);

    std::snprintf(path, sizeof(path), "%s/%s_material.json", dir, m.name.c_str());
    if (std::filesystem::exists(path)) {
        auto data = ReadFile(path);
        if (!data.empty()) {
            const char* str = (const char*)data.data();
            const char* r = std::strstr(str, "roughness");
            if (r) { r = std::strchr(r, ':'); if (r) m.roughnessVal = std::strtof(r+1, nullptr); }
            const char* me = std::strstr(str, "metalness");
            if (me) { me = std::strchr(me, ':'); if (me) m.metalnessVal = std::strtof(me+1, nullptr); }
        }
    }
    return m;
}

bool LoadRMSHModel(ViewerState& vs, const char* path)
{
    std::vector<unsigned char> file = ReadFile(path);
    if (file.empty()) return false;
    if (file.size() < 26) return false;
    if (std::memcmp(file.data(), "RMSH", 4) != 0) return false;

    u32 vcount = 0, icount = 0;
    std::memcpy(&vcount, file.data() + 8, 4);
    std::memcpy(&icount, file.data() + 12, 4);
    u8 hasNormals = file[16];
    u8 hasTexcoords = file[17];

    if (vcount == 0 || icount == 0) return false;

    size_t posBytes = vcount * 3 * sizeof(float);
    size_t normBytes = hasNormals ? vcount * 3 * sizeof(float) : 0;
    size_t uvBytes = hasTexcoords ? vcount * 2 * sizeof(float) : 0;
    size_t idxBytes = icount * sizeof(u32);
    if (26 + posBytes + normBytes + uvBytes + idxBytes > file.size()) return false;

    // The body is planar: [positions][normals][texcoords][indices].
    const unsigned char* posP = file.data() + 26;
    const unsigned char* normP = posP + posBytes;
    const unsigned char* uvP = normP + normBytes;
    const unsigned char* idxP = uvP + uvBytes;

    // Interleave to [pos(3), normal(3), uv(2)] per vertex for the 3D shader
    // (attribute locations 0/1/2). Missing normals default to +Y, UVs to (0,0).
    // Positions are Y-up sprite-pixel units (x=spriteX, y=height relief,
    // z=spriteY; the flat bottom polygon sits at y=0): far too large for the
    // viewer's camera. Normalize for display: center x/z into [-1,1] (uniform
    // scale, ground-plane aspect preserved), y into [0, 0.5] by its own range
    // (relief exaggerated). Passing spriteY through as world Y instead would
    // roll the car 90 degrees onto its side, wheels toward the sky.
    float minX = 0, maxX = 0, minZ = 0, maxZ = 0, maxY = 0;
    for (u32 i = 0; i < vcount; ++i) {
        float x, y, z;
        std::memcpy(&x, posP + i * 12, 4); std::memcpy(&y, posP + i * 12 + 4, 4); std::memcpy(&z, posP + i * 12 + 8, 4);
        if (i == 0) { minX = maxX = x; minZ = maxZ = z; }
        minX = std::min(minX, x); maxX = std::max(maxX, x);
        minZ = std::min(minZ, z); maxZ = std::max(maxZ, z);
        maxY = std::max(maxY, y);
    }
    const float rangeXZ = std::max(maxX - minX, maxZ - minZ);
    const float sXZ = rangeXZ > 0 ? 2.0f / rangeXZ : 1.0f;
    const float cx = 0.5f * (minX + maxX), cz = 0.5f * (minZ + maxZ);
    const float sY = maxY > 0 ? 0.5f / maxY : 0.0f;

    std::vector<float> verts;
    verts.reserve((size_t)vcount * 8);
    for (u32 i = 0; i < vcount; ++i) {
        float x, y, z;
        std::memcpy(&x, posP + i * 12, 4); std::memcpy(&y, posP + i * 12 + 4, 4); std::memcpy(&z, posP + i * 12 + 8, 4);
        float nx = 0.0f, ny = 1.0f, nz = 0.0f;
        if (hasNormals) {
            std::memcpy(&nx, normP + i * 12, 4); std::memcpy(&ny, normP + i * 12 + 4, 4); std::memcpy(&nz, normP + i * 12 + 8, 4);
        }
        float u = 0.0f, v = 0.0f;
        if (hasTexcoords) {
            std::memcpy(&u, uvP + i * 8, 4); std::memcpy(&v, uvP + i * 8 + 4, 4);
        }
        verts.push_back((x - cx) * sXZ); verts.push_back(y * sY); verts.push_back((z - cz) * sXZ);
        verts.push_back(nx); verts.push_back(ny); verts.push_back(nz);
        verts.push_back(u); verts.push_back(v);
    }
    std::vector<unsigned short> idx;
    idx.reserve(icount);
    for (u32 i = 0; i < icount; ++i) {
        u32 v;
        std::memcpy(&v, idxP + i * 4, 4);
        idx.push_back((unsigned short)v);
    }

    // Setup VAO/VBO/EBO: one interleaved buffer, stride 8 floats.
    GLuint mVao = 0, mVbo = 0, mEbo = 0;
    glGenVertexArrays(1, &mVao);
    glGenBuffers(1, &mVbo);
    glGenBuffers(1, &mEbo);

    glBindVertexArray(mVao);
    glBindBuffer(GL_ARRAY_BUFFER, mVbo);
    glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(float), verts.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mEbo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.size() * sizeof(unsigned short), idx.data(), GL_STATIC_DRAW);

    const int stride = 8 * (int)sizeof(float);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void*)0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, (void*)(6 * sizeof(float)));
    glBindVertexArray(0);

    vs.mesh.vao = mVao;
    vs.mesh.vbo = mVbo;
    vs.mesh.ebo = mEbo;
    vs.mesh.indexCount = icount;
    vs.mesh.loaded = true;
    vs.meshPath = path;
    if (vs.verbose) std::printf("[verbose] RMSH %s: %u verts, %u indices (normals=%d texcoords=%d)\n",
                                path, vcount, icount, (int)hasNormals, (int)hasTexcoords);
    return true;
}


// (Re)load the RMSH mesh for the currently selected model from the cache dir.
// Frees the previous mesh's GL objects first; leaves vs.mesh.loaded=false when
// no .bin is cached for the model (mesh mode then falls back to the quad).
void ReloadMeshForSelected(ViewerState& vs)
{
    if (vs.mesh.vao) glDeleteVertexArrays(1, &vs.mesh.vao);
    if (vs.mesh.vbo) glDeleteBuffers(1, &vs.mesh.vbo);
    if (vs.mesh.ebo) glDeleteBuffers(1, &vs.mesh.ebo);
    vs.mesh = ModelMesh{};
    if (vs.cacheDir.empty() || vs.models.empty()) return;
    const ModelAsset& m = vs.models[vs.selectedModel];
    char binPath[512];
    std::snprintf(binPath, sizeof(binPath), "%s/%s/%s.bin", vs.cacheDir.c_str(), m.name.c_str(), m.name.c_str());
    if (std::filesystem::exists(binPath) && LoadRMSHModel(vs, binPath)) {
        std::printf("[Viewer] Loaded RMSH model from %s\n", binPath);
    } else if (vs.verbose) {
        std::printf("[verbose] no RMSH mesh for %s in %s\n", m.name.c_str(), vs.cacheDir.c_str());
    }
}

bool LoadModels(ViewerState& vs, const char* assetDir)
{
    if (!std::filesystem::exists(assetDir)) {
        std::fprintf(stderr, "Asset dir %s not found\n", assetDir);
        return false;
    }
    for (auto& entry : std::filesystem::directory_iterator(assetDir)) {
        if (!entry.is_directory()) continue;
        ModelAsset m = LoadModelAssets(entry.path().c_str());
        if (m.albedo || m.heightmap) {
            vs.models.push_back(std::move(m));
        }
    }
    std::sort(vs.models.begin(), vs.models.end(),
              [](const ModelAsset& a, const ModelAsset& b){ return a.name < b.name; });
    std::printf("Loaded %zu models\n", vs.models.size());
    for (size_t i=0;i<vs.models.size();i++) std::printf("  %zu: %s\n", i, vs.models[i].name.c_str());
    return !vs.models.empty();
}

// --- Shader sources ---
static const char* kVS = R"(
#version 330 core
layout(location=0) in vec2 aPos;  // NDC quad
layout(location=1) in vec2 aUV;
out vec2 vUV;
uniform mat4 uMVP;
void main() {
    gl_Position = uMVP * vec4(aPos, 0.0, 1.0);
    vUV = aUV;
}
)";

static const char* kFS = R"(
#version 330 core
uniform sampler2D uAlbedo;
uniform sampler2D uHeightmap;
uniform sampler2D uNormalmap;
uniform sampler2D uRoughness;
uniform sampler2D uMetalness;
uniform vec3 uLightPos;
uniform vec3 uLightCol;
uniform float uLightIntensity;
uniform int uMode3D;
uniform float uHeightScale;
in vec2 vUV;
out vec4 oColor;
void main() {
    vec4 albedo = texture(uAlbedo, vUV);
    if (albedo.a < 0.05) discard;  // alpha test
    float height = texture(uHeightmap, vUV).r;
    vec3 normal = vec3(0,1,0);
    if (uMode3D == 1) {
        vec2 nm = texture(uNormalmap, vUV).rg * 2.0 - 1.0;
        normal = normalize(vec3(nm.x, nm.y, sqrt(max(0.0, 1.0 - dot(nm.xy, nm.xy)))));
        albedo.a *= smoothstep(0.0, 0.05, height);
    }
    float rough = clamp(texture(uRoughness, vUV).r, 0.05, 1.0); // >0: G divides by sqrt(rough) terms
    float metal = texture(uMetalness, vUV).r;
    vec3 L = normalize(uLightPos);
    vec3 V = vec3(0,0,1);
    vec3 H = normalize(L + V);
    float NdotL = max(dot(normal, L), 0.0);
    float NdotH = max(dot(normal, H), 0.0);
    float NdotV = max(dot(normal, V), 0.0);
    float a2 = rough * rough;
    float denom = NdotV * NdotV * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159 * denom * denom);
    float F = mix(pow(1.0 - NdotH, 5.0), 1.0, metal);
    float G = 2.0 * NdotL * NdotV / (NdotV + sqrt(NdotV * NdotV * (1.0 - rough) + rough));
    vec3 spec = vec3(D * F * G / (4.0 * NdotV + 1e-5));
    vec3 kd = vec3((1.0 - F) * (1.0 - metal));
    vec3 diffuse = kd * albedo.rgb / 3.14159;
    vec3 light = uLightCol * uLightIntensity * (diffuse + spec) * NdotL;
    vec3 ambient = albedo.rgb * 0.2;
    oColor = vec4(ambient + light, albedo.a);
}
)";

// 3D model shader: draws RMSH .bin mesh with positions/normals/texcoords
static const char* kVS3D = R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aUV;
out vec2 vUV;
uniform mat4 uMVP;
uniform mat4 uModel;
void main() {
    gl_Position = uMVP * uModel * vec4(aPos, 1.0);
    vUV = aUV;
}
)";

static const char* kFS3D = R"(
#version 330 core
uniform sampler2D uAlbedo;
uniform sampler2D uNormalmap;
uniform sampler2D uRoughness;
uniform sampler2D uMetalness;
uniform vec3 uLightPos;
uniform vec3 uLightCol;
uniform float uLightIntensity;
in vec2 vUV;
out vec4 oColor;
void main() {
    vec4 albedo = texture(uAlbedo, vUV);
    if (albedo.a < 0.05) discard;
    vec2 nm = texture(uNormalmap, vUV).rg * 2.0 - 1.0;
    vec3 normal = normalize(vec3(nm.x, nm.y, sqrt(max(0.0, 1.0 - dot(nm, nm)))));
    float rough = clamp(texture(uRoughness, vUV).r, 0.05, 1.0); // >0: G divides by sqrt(rough) terms
    float metal = texture(uMetalness, vUV).r;
    vec3 L = normalize(uLightPos);
    vec3 V = vec3(0,0,1);
    vec3 H = normalize(L + V);
    float NdotL = max(dot(normal, L), 0.0);
    float NdotH = max(dot(normal, H), 0.0);
    float NdotV = max(dot(normal, V), 0.0);
    float a2 = rough * rough;
    float denom = NdotV * NdotV * (a2 - 1.0) + 1.0;
    float D = a2 / (3.14159 * denom * denom);
    float F = mix(pow(1.0 - NdotH, 5.0), 1.0, metal);
    float G = 2.0 * NdotL * NdotV / (NdotV + sqrt(NdotV * NdotV * (1.0 - rough) + rough));
    vec3 spec = vec3(D * F * G / (4.0 * NdotV + 1e-5));
    vec3 kd = vec3((1.0 - F) * (1.0 - metal));
    vec3 diffuse = kd * albedo.rgb / 3.14159;
    vec3 light = uLightCol * uLightIntensity * (diffuse + spec) * NdotL;
    vec3 ambient = albedo.rgb * 0.2;
    oColor = vec4(ambient + light, albedo.a);
}
)";

// --- Viewer init / shutdown ---

bool InitViewer(ViewerState& vs, const char* assetDir, const char* cacheDir)
{
    gVerbose = vs.verbose;
    if (gVerbose && cacheDir && *cacheDir) std::printf("[verbose] cache dir: %s\n", cacheDir);
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return false;
    }
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 8);
    vs.window = SDL_CreateWindow("reG2 PBR Model Viewer", vs.viewW, vs.viewH,
                                 SDL_WINDOW_OPENGL | SDL_WINDOW_RESIZABLE);
    if (!vs.window) {
        std::fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        return false;
    }
    vs.glContext = SDL_GL_CreateContext(vs.window);
    if (!vs.glContext) {
        std::fprintf(stderr, "SDL_GL_CreateContext failed: %s\n", SDL_GetError());
        return false;
    }
    SDL_GL_MakeCurrent(vs.window, vs.glContext);
    SDL_GL_SetSwapInterval(1);

    if (!LoadModels(vs, assetDir)) {
        std::fprintf(stderr, "No models found in %s\n", assetDir);
        return false;
    }
    vs.selectedModel = 0;

    // Load the RMSH mesh for the first model (reloaded on every model switch).
    if (cacheDir && *cacheDir) vs.cacheDir = cacheDir;
    ReloadMeshForSelected(vs);

    GLuint vsId = CompileShader(GL_VERTEX_SHADER, kVS);
    GLuint fsId = CompileShader(GL_FRAGMENT_SHADER, kFS);
    vs.shader = LinkProgram(vsId, fsId);
    glDeleteShader(vsId);
    glDeleteShader(fsId);
    if (!vs.shader) return false;

    vs.uMVP = glGetUniformLocation(vs.shader, "uMVP");
    vs.uAlbedo = glGetUniformLocation(vs.shader, "uAlbedo");
    vs.uHeightmap = glGetUniformLocation(vs.shader, "uHeightmap");
    vs.uNormalmap = glGetUniformLocation(vs.shader, "uNormalmap");
    vs.uRoughness = glGetUniformLocation(vs.shader, "uRoughness");
    vs.uMetalness = glGetUniformLocation(vs.shader, "uMetalness");
    vs.uLightPos = glGetUniformLocation(vs.shader, "uLightPos");
    vs.uLightCol = glGetUniformLocation(vs.shader, "uLightCol");
    vs.uLightIntensity = glGetUniformLocation(vs.shader, "uLightIntensity");
    vs.uMode3D = glGetUniformLocation(vs.shader, "uMode3D");
    vs.uHeightScale = glGetUniformLocation(vs.shader, "uHeightScale");

    // 3D model shader
    GLuint vs3D = CompileShader(GL_VERTEX_SHADER, kVS3D);
    GLuint fs3D = CompileShader(GL_FRAGMENT_SHADER, kFS3D);
    vs.shader3D = LinkProgram(vs3D, fs3D);
    glDeleteShader(vs3D);
    glDeleteShader(fs3D);
    if (vs.shader3D) {
        vs.uModel = glGetUniformLocation(vs.shader3D, "uModel");
        vs.uMVP3D = glGetUniformLocation(vs.shader3D, "uMVP");
        vs.uAlbedo3D = glGetUniformLocation(vs.shader3D, "uAlbedo");
        vs.uNormalmap3D = glGetUniformLocation(vs.shader3D, "uNormalmap");
        vs.uRoughness3D = glGetUniformLocation(vs.shader3D, "uRoughness");
        vs.uMetalness3D = glGetUniformLocation(vs.shader3D, "uMetalness");
        vs.uLightPos3D = glGetUniformLocation(vs.shader3D, "uLightPos");
        vs.uLightCol3D = glGetUniformLocation(vs.shader3D, "uLightCol");
        vs.uLightIntensity3D = glGetUniformLocation(vs.shader3D, "uLightIntensity");
    }

    glGenVertexArrays(1, &vs.vao);
    glGenBuffers(1, &vs.vbo);
    glGenBuffers(1, &vs.ebo);
    glBindVertexArray(vs.vao);
    glBindBuffer(GL_ARRAY_BUFFER, vs.vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(gQuadVerts), gQuadVerts, GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, vs.ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(gQuadIdx), gQuadIdx, GL_STATIC_DRAW);
    // gQuadVerts rows are {x, y, z, u, v}: stride 5 floats, uv at offset 3 floats.
    glEnableVertexAttribArray(0); glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 5*sizeof(float), (void*)0);
    glEnableVertexAttribArray(1); glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5*sizeof(float), (void*)(3*sizeof(float)));
    glBindVertexArray(0);

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glClearColor(0.15f, 0.15f, 0.18f, 1.0f);

    vs.lastTime = SDL_GetTicksNS() / 1e9;
    return true;
}

void ShutdownViewer(ViewerState& vs)
{
    for (auto& m : vs.models) {
        if (m.albedo) glDeleteTextures(1, &m.albedo);
        if (m.heightmap) glDeleteTextures(1, &m.heightmap);
        if (m.normalmap) glDeleteTextures(1, &m.normalmap);
        if (m.roughness) glDeleteTextures(1, &m.roughness);
        if (m.metalness) glDeleteTextures(1, &m.metalness);
    }
    if (vs.shader) glDeleteProgram(vs.shader);
    if (vs.shader3D) glDeleteProgram(vs.shader3D);
    if (vs.mesh.vao) glDeleteVertexArrays(1, &vs.mesh.vao);
    if (vs.mesh.vbo) glDeleteBuffers(1, &vs.mesh.vbo);
    if (vs.mesh.ebo) glDeleteBuffers(1, &vs.mesh.ebo);
    if (vs.vao) glDeleteVertexArrays(1, &vs.vao);
    if (vs.vbo) glDeleteBuffers(1, &vs.vbo);
    if (vs.ebo) glDeleteBuffers(1, &vs.ebo);
    if (vs.glContext) SDL_GL_DestroyContext(vs.glContext);
    if (vs.window) SDL_DestroyWindow(vs.window);
    SDL_Quit();
}

// --- Frame render ---

void RenderFrame(ViewerState& vs)
{
    double now = SDL_GetTicksNS() / 1e9;
    float dt = float(now - vs.lastTime);
    vs.lastTime = now;
    vs.elapsed += dt;

    vs.camera.yaw += dt * 0.15f;
    vs.light.yaw += dt * 0.35f;

    glViewport(0, 0, vs.viewW, vs.viewH);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    Vec3 eye = vs.camera.eye();
    Mat4 view = LookAt(eye, vs.camera.target, {0,1,0});
    Mat4 proj = Perspective(0.785f, float(vs.viewW)/vs.viewH, 0.1f, 100.0f);
    Mat4 mvp = Mul(proj, view);
    Mat4 modelMatrix = Mat4{{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}};

    const ModelAsset& m = vs.models[vs.selectedModel];

    // Choose rendering path: 3D model from RMSH .bin when loaded and mesh mode, otherwise billboard quad
    if (vs.mesh.loaded && !vs.billboardMode) {
        // 3D model: 3D shader, MVP + model matrix, light. The mesh VAO/VBO/EBO were
        // configured by LoadRMSHModel (interleaved [pos,normal,uv], u16 indices);
        // do not re-specify attribute pointers here, that would capture whatever
        // buffer happens to be bound and corrupt the VAO.
        glUseProgram(vs.shader3D);
        glUniformMatrix4fv(vs.uMVP3D, 1, GL_FALSE, mvp.m);
        if (vs.uModel >= 0) glUniformMatrix4fv(vs.uModel, 1, GL_FALSE, modelMatrix.m);
        Vec3 lp = vs.light.position();
        glUniform3f(vs.uLightPos3D, lp.x, lp.y, lp.z);
        glUniform3f(vs.uLightCol3D, vs.light.color.x, vs.light.color.y, vs.light.color.z);
        glUniform1f(vs.uLightIntensity3D, vs.light.intensity);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, m.albedo);    glUniform1i(vs.uAlbedo3D, 0);
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, m.normalmap); glUniform1i(vs.uNormalmap3D, 1);
        glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, m.roughness); glUniform1i(vs.uRoughness3D, 2);
        glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, m.metalness); glUniform1i(vs.uMetalness3D, 3);
        glBindVertexArray(vs.mesh.vao);
        glDrawElements(GL_TRIANGLES, (GLsizei)vs.mesh.indexCount, GL_UNSIGNED_SHORT, nullptr);
        vs.lastTris = (int)(vs.mesh.indexCount / 3);
        glBindVertexArray(0);
    } else {
        // Billboard quad fallback: existing path
        glUseProgram(vs.shader);
        glUniformMatrix4fv(vs.uMVP, 1, GL_FALSE, mvp.m);
        Vec3 lp = vs.light.position();
        glUniform3f(vs.uLightPos, lp.x, lp.y, lp.z);
        glUniform3f(vs.uLightCol, vs.light.color.x, vs.light.color.y, vs.light.color.z);
        glUniform1f(vs.uLightIntensity, vs.light.intensity);
        glUniform1i(vs.uMode3D, vs.billboardMode ? 0 : 1);
        glUniform1f(vs.uHeightScale, 1.0f);
        glUniform1i(vs.uAlbedo, 0);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, m.albedo);   glUniform1i(vs.uAlbedo, 0);
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, m.heightmap); glUniform1i(vs.uHeightmap, 1);
        glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, m.normalmap); glUniform1i(vs.uNormalmap, 2);
        glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, m.roughness); glUniform1i(vs.uRoughness, 3);
        glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D, m.metalness); glUniform1i(vs.uMetalness, 4);
        glBindVertexArray(vs.vao);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, nullptr);
        vs.lastTris = 2;
        glBindVertexArray(0);
    }

    static int frames = 0; static double t = 0;
    frames++; t += dt;
    if (t >= 1.0) {
        char title[128];
        std::snprintf(title, sizeof(title), "reG2 Viewer: %s  [%s]  %.1f FPS",
                      m.name.c_str(), vs.billboardMode ? "Billboard" : "Heightfield", frames / t);
        SDL_SetWindowTitle(vs.window, title);
        frames = 0; t = 0;
    }

    vs.frames++;
    if (vs.verbose && vs.frames % 60 == 0) {
        std::printf("[verbose] frame %d mode=%s model=%s tris=%d yaw=%.2f\n",
                    vs.frames, vs.billboardMode ? "billboard" : (vs.mesh.loaded ? "mesh" : "quad"),
                    m.name.c_str(), vs.lastTris, vs.camera.yaw);
        std::fflush(stdout);
    }
    if (vs.maxFrames > 0 && vs.frames >= vs.maxFrames) {
        if (!vs.screenshotPath.empty()) CaptureScreenshot(vs, vs.screenshotPath.c_str());
        vs.running = false;
    }
}

// Read back the back buffer (called from RenderFrame, before the swap) and write a
// binary PPM (top row first). Prints how many pixels differ from the clear colour,
// which answers "is the screen blank?" without anyone having to look at the window.
void CaptureScreenshot(ViewerState& vs, const char* path)
{
    const int w = vs.viewW, h = vs.viewH;
    auto countNonBg = [](const std::vector<unsigned char>& px) {
        size_t nonBg = 0;
        for (size_t i = 0; i + 3 < px.size(); i += 4) {
            int dr = (int)px[i] - 38, dg = (int)px[i + 1] - 38, db = (int)px[i + 2] - 46;
            if (dr * dr + dg * dg + db * db > 12) nonBg++;
        }
        return nonBg;
    };
    glFinish();
    std::vector<unsigned char> px((size_t)w * h * 4);
    glReadBuffer(GL_BACK);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    // Clear colour is (0.15, 0.15, 0.18) floats, i.e. about (38, 38, 46) bytes.
    const size_t nonBg = countNonBg(px);
    FILE* f = std::fopen(path, "wb");
    if (!f) {
        std::fprintf(stderr, "[Viewer] cannot write screenshot %s\n", path);
        return;
    }
    std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int y = h - 1; y >= 0; --y) { // GL rows are bottom-first; PPM is top-first
        const unsigned char* row = &px[(size_t)y * w * 4];
        for (int x = 0; x < w; ++x) std::fwrite(row + x * 4, 1, 3, f);
    }
    std::fclose(f);
    std::printf("[Viewer] screenshot %s: %zu/%zu px non-background (%.2f%%)\n",
                path, nonBg, (size_t)w * h, 100.0 * (double)nonBg / ((double)w * h));
}

// --- Event handling ---

// Cycle the selected model by delta (wrapping), reloading its RMSH mesh on change.
static void CycleModel(ViewerState& vs, int delta)
{
    if (vs.models.empty()) return;
    const int n = (int)vs.models.size();
    const int old = vs.selectedModel;
    vs.selectedModel = ((old + delta) % n + n) % n;
    if (vs.selectedModel != old) ReloadMeshForSelected(vs);
}

void HandleEvent(ViewerState& vs, const SDL_Event& e)
{
    switch (e.type) {
    case SDL_EVENT_QUIT:
        vs.running = false; break;
    case SDL_EVENT_WINDOW_RESIZED:
        vs.viewW = e.window.data1; vs.viewH = e.window.data2; break;
    case SDL_EVENT_KEY_DOWN:
        switch (e.key.key) {
        case SDLK_ESCAPE: vs.running = false; break;
        case SDLK_RIGHT: CycleModel(vs, +1); break;
        case SDLK_LEFT: CycleModel(vs, -1); break;
        case SDLK_UP: vs.camera.pitch = std::min(vs.camera.pitch + 0.1f, 1.45f); break;
        case SDLK_DOWN: vs.camera.pitch = std::max(vs.camera.pitch - 0.1f, 0.05f); break;
        case SDLK_PAGEUP: CycleModel(vs, +10); break;
        case SDLK_PAGEDOWN: CycleModel(vs, -10); break;
        case SDLK_B:
            vs.billboardMode = !vs.billboardMode; break;
        case SDLK_R:
            for (auto& m : vs.models) {
                if (m.albedo) glDeleteTextures(1, &m.albedo);
                if (m.heightmap) glDeleteTextures(1, &m.heightmap);
                if (m.normalmap) glDeleteTextures(1, &m.normalmap);
                if (m.roughness) glDeleteTextures(1, &m.roughness);
                if (m.metalness) glDeleteTextures(1, &m.metalness);
            }
            vs.models.clear();
            LoadModels(vs, "assets/pbr/cars");
            if (!vs.models.empty() && vs.selectedModel >= (int)vs.models.size()) vs.selectedModel = 0;
            ReloadMeshForSelected(vs);
            break;
        }
        break;
    }
}
