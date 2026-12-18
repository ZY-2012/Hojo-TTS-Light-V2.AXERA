// Hojo-TTS-Light-V2.AXERA — AX650 C++ runtime: text + reference wav -> 24 kHz speech.
//
// 8 axmodels: audio_vae_encode, audio_vae_decode_chunk, spk_body,
//             hojo_qwen_prefill_{256,512}, hojo_qwen_decode_{256,512},
//             hojo_dit_frame_cached_1
// Host side: wav/resample, log-mel, SentencePiece BPE tokenizer (tokenizer.bin),
// embedding lookup, speaker/VAE projections, mask/RoPE/KV cache, single-step DiT.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#include <sys/stat.h>

#include "audio.hpp"
#include "ax_runner.hpp"
#include "tokenizer.hpp"
#include "text_split.hpp"
#include "hojo_config.h"

namespace {

constexpr int kSpkStats = 6912;
constexpr int kAdalnDim = 6144;
constexpr int kMaxPos = 2048;

const char* kPrefix =
    "Transform the text into speech output, utilizing the distinct voice of the provided "
    "speech sample.\nvoice reference:\n<|im_start|>";
const char* kMid = "<|im_end|>\n<|im_start|>";

struct Args {
    std::string model_dir = "models";
    std::string assets = "models/assets";
    std::string text = "你好，欢迎使用语音合成模型。";
    std::string reference = "samples/reference_zh.wav";
    std::string output = "out.wav";
    std::string ref_cache = "cache/ref";
    int seed = 42;
    int max_new_frames = 0;
    float stop_threshold = 0.3f;
    double ref_max_seconds = 4.8;
    bool split = false;
    double split_sec = 18.0;
    bool stream = false;
    int diffusion_steps = 4;
    bool normalize_ref = true;
};

struct Assets {
    std::vector<float> embed;          // [16385][1024]
    std::vector<float> lm_spk_w;       // [1024][256]
    std::vector<float> stop_w;         // [2][1024]
    std::vector<float> stop_b;         // [2]
    std::vector<float> vae_to_lm;      // [1024][64]
    std::vector<float> vae_norm_w, vae_norm_b;  // [1024]
    std::vector<float> dit_times, dit_delta, dit_strength, dit_step;  // [1,1024]
    std::vector<float> dit_times4, dit_delta4, dit_strength4, dit_step4;  // 4-step
    std::vector<float> dit_adaln;      // [4][6144][256]
    std::vector<float> mel_fb;         // [80][257]
    std::vector<float> mel_win;        // [400]
    std::vector<float> bn_mean, bn_var, bn_w, bn_b;  // [6912]
    std::vector<float> lin_w, lin_b;   // [256][6912], [256]
    std::vector<float> qwen_cos, qwen_sin;  // [2048][128]
};

static bool load_npy_asset(const std::string& dir, const char* name, std::vector<float>& out) {
    hojo::Npy n;
    if (!hojo::read_npy(dir + "/" + name, n)) return false;
    out.swap(n.data);
    return true;
}

static bool load_assets(const std::string& dir, Assets& a) {
    bool ok =
        load_npy_asset(dir, "embed_tokens.npy", a.embed) &&
        load_npy_asset(dir, "lm_speaker_linear_w.npy", a.lm_spk_w) &&
        load_npy_asset(dir, "stop_w.npy", a.stop_w) &&
        load_npy_asset(dir, "stop_b.npy", a.stop_b) &&
        load_npy_asset(dir, "vae_to_lm_w.npy", a.vae_to_lm) &&
        load_npy_asset(dir, "vae_input_norm_w.npy", a.vae_norm_w) &&
        load_npy_asset(dir, "vae_input_norm_b.npy", a.vae_norm_b) &&
        load_npy_asset(dir, "dit_times.npy", a.dit_times) &&
        load_npy_asset(dir, "dit_delta.npy", a.dit_delta) &&
        load_npy_asset(dir, "dit_strength.npy", a.dit_strength) &&
        load_npy_asset(dir, "dit_step_condition.npy", a.dit_step) &&
        load_npy_asset(dir, "dit_times_4.npy", a.dit_times4) &&
        load_npy_asset(dir, "dit_delta_4.npy", a.dit_delta4) &&
        load_npy_asset(dir, "dit_strength_4.npy", a.dit_strength4) &&
        load_npy_asset(dir, "dit_step_condition_4.npy", a.dit_step4) &&
        load_npy_asset(dir, "dit_adaln_w.npy", a.dit_adaln) &&
        load_npy_asset(dir, "mel_filter.npy", a.mel_fb) &&
        load_npy_asset(dir, "mel_window.npy", a.mel_win) &&
        load_npy_asset(dir, "spk_bn_mean.npy", a.bn_mean) &&
        load_npy_asset(dir, "spk_bn_var.npy", a.bn_var) &&
        load_npy_asset(dir, "spk_bn_w.npy", a.bn_w) &&
        load_npy_asset(dir, "spk_bn_b.npy", a.bn_b) &&
        load_npy_asset(dir, "spk_linear_w.npy", a.lin_w) &&
        load_npy_asset(dir, "spk_linear_b.npy", a.lin_b);
    if (!ok) return false;
    hojo::Npy inv;
    if (!hojo::read_npy(dir + "/qwen_inv_freq.npy", inv)) return false;
    if (inv.data.size() != 64) return false;
    a.qwen_cos.assign(static_cast<size_t>(kMaxPos) * 128, 0.f);
    a.qwen_sin.assign(static_cast<size_t>(kMaxPos) * 128, 0.f);
    for (int p = 0; p < kMaxPos; ++p) {
        for (int i = 0; i < 64; ++i) {
            const double f = static_cast<double>(p) * inv.data[i];
            const float c = static_cast<float>(std::cos(f) * kQwenRopeScale);
            const float s = static_cast<float>(std::sin(f) * kQwenRopeScale);
            a.qwen_cos[static_cast<size_t>(p) * 128 + i] = c;
            a.qwen_cos[static_cast<size_t>(p) * 128 + 64 + i] = c;
            a.qwen_sin[static_cast<size_t>(p) * 128 + i] = s;
            a.qwen_sin[static_cast<size_t>(p) * 128 + 64 + i] = s;
        }
    }
    return true;
}

static int count_cp(const std::string& s, int* cjk) {
    int n = 0;
    if (cjk) *cjk = 0;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        unsigned cp = c;
        size_t len = 1;
        if (c >= 0xF0) { cp = c & 0x07u; len = 4; }
        else if (c >= 0xE0) { cp = c & 0x0Fu; len = 3; }
        else if (c >= 0xC0) { cp = c & 0x1Fu; len = 2; }
        if (i + len > s.size()) len = 1, cp = c;
        for (size_t k = 1; k < len; ++k)
            cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3Fu);
        if (cjk && cp >= 0x4E00 && cp <= 0x9FFF) ++(*cjk);
        ++n;
        i += len;
    }
    return n;
}

static int estimate_max_frames(const std::string& text, int max_decode_length = 750,
                               double max_audio_seconds = 300.0) {
    int cjk = 0;
    const int n_chars = std::max(1, count_cp(text, &cjk));
    double seconds;
    if (cjk >= 0.3 * n_chars) seconds = n_chars / 4.0 + 0.8;
    else seconds = n_chars / 12.0 + 0.8;
    if (max_audio_seconds > 0) seconds = std::min(seconds, max_audio_seconds);
    const int frames = static_cast<int>(seconds * 12.5) + 8;
    return std::max(1, std::min(frames, max_decode_length));
}

static double softmax_stop_prob(const Assets& A, const float* hidden) {
    double l0 = A.stop_b[0], l1 = A.stop_b[1];
    const float* w0 = &A.stop_w[0];
    const float* w1 = &A.stop_w[kHidden];
    for (int i = 0; i < kHidden; ++i) {
        l0 += double(w0[i]) * hidden[i];
        l1 += double(w1[i]) * hidden[i];
    }
    const double m = std::max(l0, l1);
    const double e0 = std::exp(l0 - m), e1 = std::exp(l1 - m);
    return e1 / (e0 + e1);
}

static void vae_latent_embed(const Assets& A, const float* lat64, float* out1024) {
    for (int o = 0; o < kHidden; ++o) {
        double acc = 0.0;
        const float* row = &A.vae_to_lm[static_cast<size_t>(o) * 64];
        for (int c = 0; c < 64; ++c) acc += double(row[c]) * lat64[c];
        out1024[o] = static_cast<float>(acc);
    }
    double mean = 0.0;
    for (int i = 0; i < kHidden; ++i) mean += out1024[i];
    mean /= kHidden;
    double var = 0.0;
    for (int i = 0; i < kHidden; ++i) {
        const double d = out1024[i] - mean;
        var += d * d;
    }
    var /= kHidden;
    const float inv = static_cast<float>(1.0 / std::sqrt(var + 1e-5));
    for (int i = 0; i < kHidden; ++i)
        out1024[i] = (out1024[i] - static_cast<float>(mean)) * inv * A.vae_norm_w[i] + A.vae_norm_b[i];
}

static bool write_ref_cache(const std::string& path, int n_lat, const std::vector<float>& lat,
                            const std::vector<float>& spk) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fwrite(&n_lat, 4, 1, f);
    std::fwrite(lat.data(), 4, static_cast<size_t>(n_lat) * kLatent, f);
    std::fwrite(spk.data(), 4, 256, f);
    std::fclose(f);
    return true;
}

static bool read_ref_cache(const std::string& path, int& n_lat, std::vector<float>& lat,
                           std::vector<float>& spk) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    int nl = 0;
    bool ok = false;
    if (std::fread(&nl, 4, 1, f) == 1 && nl > 0 && nl <= kRefFrames) {
        std::vector<float> l(static_cast<size_t>(nl) * kLatent);
        std::vector<float> s(256, 0.f);
        if (std::fread(l.data(), 4, l.size(), f) == l.size() &&
            std::fread(s.data(), 4, 256, f) == 256) {
            lat.swap(l);
            spk.swap(s);
            n_lat = nl;
            ok = true;
        }
    }
    std::fclose(f);
    return ok;
}

static void make_dir(const std::string& dir) {
    for (size_t i = 0; i < dir.size(); ++i)
        if (dir[i] == '/') { std::string sub = dir.substr(0, i); mkdir(sub.c_str(), 0755); }
    mkdir(dir.c_str(), 0755);
}

struct Models {
    hojo::AxModel vae_enc, spk_body, vae_dec, dit;
    hojo::AxModel prefill, dec;
    int prefill_bucket = 256;
    int kv_cap = 256;
};

}  // namespace

int main(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (a == "--model-dir") args.model_dir = next();
        else if (a == "--assets") args.assets = next();
        else if (a == "--text") args.text = next();
        else if (a == "--reference" || a == "--prompt-wav") args.reference = next();
        else if (a == "--output") args.output = next();
        else if (a == "--seed") args.seed = std::atoi(next().c_str());
        else if (a == "--max-new-frames" || a == "--max-frames") args.max_new_frames = std::atoi(next().c_str());
        else if (a == "--stop-threshold") args.stop_threshold = std::strtof(next().c_str(), nullptr);
        else if (a == "--ref-max-seconds") args.ref_max_seconds = std::atof(next().c_str());
        else if (a == "--ref-cache") args.ref_cache = next();
        else if (a == "--split") args.split = true;
        else if (a == "--split-sec") args.split_sec = std::atof(next().c_str());
        else if (a == "--stream") args.stream = true;
        else if (a == "--diffusion-steps") args.diffusion_steps = std::atoi(next().c_str());
        else if (a == "--no-normalize-ref") args.normalize_ref = false;
        else if (a == "-h" || a == "--help") {
            std::printf("usage: %s --text TEXT --reference REF.wav --output OUT.wav "
                        "[--model-dir models] [--assets models/assets] [--seed 42] "
                        "[--max-new-frames N] [--stop-threshold 0.3] [--diffusion-steps 4|1] "
                        "[--split] [--stream] [--no-normalize-ref]\n",
                        argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown arg %s\n", a.c_str());
            return 2;
        }
    }
    if (args.text.empty()) {
        std::fprintf(stderr, "text must not be empty\n");
        return 2;
    }

    Assets A;
    if (!load_assets(args.assets, A)) {
        std::fprintf(stderr, "failed to load assets from %s\n", args.assets.c_str());
        return 2;
    }
    hojo::Tokenizer tok;
    if (!tok.load(args.assets + "/tokenizer.bin")) {
        std::fprintf(stderr, "failed to load tokenizer.bin from %s\n", args.assets.c_str());
        return 2;
    }

    if (args.diffusion_steps != 1 && args.diffusion_steps != 4) {
        std::fprintf(stderr, "diffusion-steps must be 1 or 4\n");
        return 2;
    }
    const std::string dit_name = args.diffusion_steps == 4
        ? "hojo_dit_frame_cached_4" : "hojo_dit_frame_cached_1";
    Models M;
    auto mpath = [&](const std::string& name) { return args.model_dir + "/" + name + ".axmodel"; };
    if (!M.vae_enc.load(mpath("audio_vae_encode")) ||
        !M.spk_body.load(mpath("spk_body")) ||
        !M.vae_dec.load(mpath("audio_vae_decode_chunk")) ||
        !M.dit.load(mpath(dit_name)) ||
        !M.prefill.load(mpath("hojo_qwen_prefill_256")) ||
        !M.dec.load(mpath("hojo_qwen_decode_256"))) {
        std::fprintf(stderr, "failed to load axmodels from %s\n", args.model_dir.c_str());
        return 3;
    }
    hojo::AxModel prefill512, dec512;
    const bool has512pre = prefill512.load(mpath("hojo_qwen_prefill_512"));
    const bool has512dec = dec512.load(mpath("hojo_qwen_decode_512"));
    {
        hojo::AxModel* ms[] = {&M.vae_enc, &M.spk_body, &M.vae_dec, &M.dit, &M.prefill, &M.dec};
        for (auto* m : ms) m->warmup();
        if (has512pre) prefill512.warmup();
        if (has512dec) dec512.warmup();
    }

    auto now = []() { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    const auto t0 = now();
    // reference feature cache key (checked before reading wav)
    std::string cache_file;
    if (!args.ref_cache.empty()) {
        struct stat stt;
        if (stat(args.reference.c_str(), &stt) == 0) {
            char key[512];
            std::snprintf(key, sizeof(key), "%s_%s_%lld_%lld_norm%d_v3",
                          args.model_dir.c_str(), args.reference.c_str(),
                          (long long)stt.st_size, (long long)stt.st_mtime,
                          args.normalize_ref ? 1 : 0);
            cache_file = args.ref_cache + "/" + std::to_string(std::hash<std::string>{}(key)) + ".ref";
        }
    }
    int n_lat = 0;
    std::vector<float> latent;
    std::vector<float> spk(256, 0.f);
    bool ref_cached = false;
    if (!cache_file.empty()) ref_cached = read_ref_cache(cache_file, n_lat, latent, spk);

    double ref_vae_ms = 0.0, spk_ms = 0.0;
    if (!ref_cached) {
        std::vector<float> wav;
        int sr = 0;
        if (!hojo::read_wav(args.reference, wav, sr)) return 4;
        if (args.normalize_ref && !wav.empty()) {
            float peak = 0.f;
            for (float v : wav) peak = std::max(peak, std::fabs(v));
            if (peak > 1e-8f) {
                const float gain = 0.9f / peak;
                for (auto& v : wav) v *= gain;
            }
        }
        std::vector<float> wav24 = hojo::resample_to(wav, sr, kSampleRate);
        size_t max_ref = static_cast<size_t>(std::min<double>(kRefSamples, kSampleRate * args.ref_max_seconds));
        if (wav24.size() > max_ref) wav24.resize(max_ref);
        const int frames = std::max(1, static_cast<int>((wav24.size() + kHop - 1) / kHop));
        n_lat = std::min(frames, kRefFrames);
        std::vector<float> in(static_cast<size_t>(kRefSamples), 0.f);
        std::memcpy(in.data(), wav24.data(), wav24.size() * sizeof(float));
        auto ta = now();
        if (!M.vae_enc.set("wav", in) || !M.vae_enc.run()) return 5;
        latent = M.vae_enc.get("latent", static_cast<size_t>(kRefFrames) * kLatent);
        if (latent.size() < static_cast<size_t>(kRefFrames) * kLatent) return 5;
        latent.resize(static_cast<size_t>(n_lat) * kLatent);
        ref_vae_ms = ms(ta, now());

        auto tb = now();
        std::vector<float> w16 = hojo::resample_to(wav, sr, 16000);
        const size_t max16 = 8 * 16000;
        if (w16.size() > max16) w16.resize(max16);
        if (w16.size() < 32000) {
            const size_t reps = (32001 + w16.size() - 1) / w16.size();
            std::vector<float> tmp;
            tmp.reserve(w16.size() * reps);
            for (size_t r = 0; r < reps; ++r) tmp.insert(tmp.end(), w16.begin(), w16.end());
            w16.swap(tmp);
        }
        std::vector<float> mel = hojo::logmel(w16, A.mel_fb, A.mel_win);
        const int mel_frames = static_cast<int>(mel.size() / 80);
        const int use_f = std::min(mel_frames, kSpkFrames);
        std::vector<float> mel_pad(static_cast<size_t>(80) * kSpkFrames, 0.f);
        std::vector<float> mask(kSpkFrames, 0.f);
        for (int i = 0; i < use_f; ++i) mask[i] = 1.f;
        for (int m = 0; m < 80; ++m)
            std::memcpy(&mel_pad[static_cast<size_t>(m) * kSpkFrames],
                        &mel[static_cast<size_t>(m) * mel_frames], use_f * sizeof(float));
        if (!M.spk_body.set("logmel", mel_pad) || !M.spk_body.set("mask", mask) ||
            !M.spk_body.run())
            return 6;
        std::vector<float> stats = M.spk_body.get("stats", kSpkStats);
        if (stats.size() != kSpkStats) return 6;
        std::vector<float> y(kSpkStats);
        for (int i = 0; i < kSpkStats; ++i)
            y[i] = (stats[i] - A.bn_mean[i]) / std::sqrt(A.bn_var[i] + 1e-5f) * A.bn_w[i] + A.bn_b[i];
#pragma omp parallel for schedule(static)
        for (int o = 0; o < 256; ++o) {
            float acc = 0.f;
            const float* row = &A.lin_w[static_cast<size_t>(o) * kSpkStats];
            for (int i = 0; i < kSpkStats; ++i) acc += row[i] * y[i];
            spk[o] = acc + A.lin_b[o];
        }
        double norm = 0.0;
        for (int o = 0; o < 256; ++o) norm += double(spk[o]) * spk[o];
        norm = std::sqrt(norm) + 1e-12;
        for (auto& v : spk) v = static_cast<float>(v / norm);
        spk_ms = ms(tb, now());
    }
    const auto t_ref = now();

    // DiT speaker modulation [4][1][6144]
    const auto t_mod0 = now();
    std::vector<float> modulation(4 * kAdalnDim, 0.f);
    const int total_rows = 4 * kAdalnDim;
#pragma omp parallel for schedule(static)
    for (int row_i = 0; row_i < total_rows; ++row_i) {
        float acc = 0.f;
        const float* row = &A.dit_adaln[static_cast<size_t>(row_i) * 256];
        for (int k = 0; k < 256; ++k) acc += row[k] * spk[k];
        modulation[row_i] = acc;
    }
    const double mod_ms = ms(t_mod0, now());

    const std::vector<int> ids_pre = tok.encode(kPrefix);
    const std::vector<int> ids_mid = tok.encode(kMid);
    std::vector<std::string> segments;
    if (args.split) segments = hojo::split_text(args.text, args.split_sec);
    else segments.push_back(args.text);
    if (segments.empty()) segments.push_back(args.text);

    std::vector<float> all_pcm;
    hojo::WavWriter writer;
    if (args.stream && !writer.open(args.output, kSampleRate)) return 15;

    double ttft = -1.0, ttfa = -1.0;
    double dit_ms = 0.0, dec_ms = 0.0, vae_dec_ms = 0.0;
    double prompt_ms = 0.0, prefill_ms = 0.0, ar_ms = 0.0, synth_ms = 0.0;
    int total_frames = 0, first_prompt = 0, first_bucket = 256, first_cap = 256;
    std::vector<float> previous(64, 0.f);
    std::mt19937 rng(static_cast<uint32_t>(args.seed));
    std::normal_distribution<float> nd(0.f, 1.f);

    for (size_t seg_i = 0; seg_i < segments.size(); ++seg_i) {
        const std::string& text = segments[seg_i];
        const auto t_prompt0 = now();
        const std::string tail_str = std::string("<|im_end|>\ntext input:\n") + text + "\n<|endofprompt|>";
        const std::vector<int> ids_tail = tok.encode(tail_str);
        const int n = static_cast<int>(ids_pre.size()) + 1 + static_cast<int>(ids_mid.size()) +
                      n_lat + static_cast<int>(ids_tail.size());
        int bucket = 0;
        for (int b : kPrefillBuckets) if (b >= n) { bucket = b; break; }
        if (bucket == 0) {
            std::fprintf(stderr, "prompt too long (%d > %d); use --split or shorter reference/text\n",
                         n, kPrefillBuckets[1]);
            return 7;
        }
        int budget = 2 * estimate_max_frames(text);
        if (args.max_new_frames > 0) budget = std::min(budget, args.max_new_frames);
        int needed = std::min(kMaxPos, n + budget - 1);
        int cap = 0;
        for (int c : kCaps) if (c >= needed) { cap = c; break; }
        if (cap == 0) {
            cap = kCaps[1];
            budget = std::max(1, std::min(budget, cap - n));
        }
        if (n > cap) {
            std::fprintf(stderr, "prompt length %d exceeds KV capacity %d\n", n, cap);
            return 7;
        }
        hojo::AxModel& pre_m = (bucket == 512) ? (has512pre ? prefill512 : M.prefill) : M.prefill;
        hojo::AxModel& dec_m = (cap == 512) ? (has512dec ? dec512 : M.dec) : M.dec;
        if (bucket == 512 && !has512pre) { std::fprintf(stderr, "missing prefill_512\n"); return 3; }
        if (cap == 512 && !has512dec) { std::fprintf(stderr, "missing decode_512\n"); return 3; }
        if (seg_i == 0) { first_prompt = n; first_bucket = bucket; first_cap = cap; }

        std::vector<float> embeds(static_cast<size_t>(bucket) * kHidden, 0.f);
        auto put_rows = [&](int row, const std::vector<int>& ids) {
            for (size_t i = 0; i < ids.size(); ++i)
                std::memcpy(&embeds[static_cast<size_t>(row + i) * kHidden],
                            &A.embed[static_cast<size_t>(ids[i]) * kHidden], kHidden * sizeof(float));
        };
        put_rows(0, ids_pre);
        const int spk_pos = static_cast<int>(ids_pre.size());
        {
            float* dst = &embeds[static_cast<size_t>(spk_pos) * kHidden];
            for (int o = 0; o < kHidden; ++o) {
                double acc = 0.0;
                const float* row = &A.lm_spk_w[static_cast<size_t>(o) * 256];
                for (int i = 0; i < 256; ++i) acc += double(row[i]) * spk[i];
                dst[o] = static_cast<float>(acc);
            }
        }
        put_rows(spk_pos + 1, ids_mid);
        const int audio_start = spk_pos + 1 + static_cast<int>(ids_mid.size());
        std::vector<float> lat_emb(kHidden);
        for (int t = 0; t < n_lat; ++t) {
            vae_latent_embed(A, &latent[static_cast<size_t>(t) * kLatent], lat_emb.data());
            std::memcpy(&embeds[static_cast<size_t>(audio_start + t) * kHidden],
                        lat_emb.data(), kHidden * sizeof(float));
        }
        put_rows(audio_start + n_lat, ids_tail);
        const auto t_prompt1 = now();
        prompt_ms += ms(t_prompt0, t_prompt1);

        const auto t_pre = now();
        if (!pre_m.set("inputs_embeds", embeds) || !pre_m.run()) return 8;
        std::vector<float> hidden_all = pre_m.get("hidden", static_cast<size_t>(bucket) * kHidden);
        if (hidden_all.size() < static_cast<size_t>(bucket) * kHidden) return 8;
        std::vector<std::vector<float>> kv(14);
        for (int i = 0; i < kLayers; ++i) {
            auto kp = pre_m.get("k" + std::to_string(i),
                                static_cast<size_t>(kKvHeads) * bucket * kHeadDim);
            auto vp = pre_m.get("v" + std::to_string(i),
                                static_cast<size_t>(kKvHeads) * bucket * kHeadDim);
            if (kp.size() != static_cast<size_t>(kKvHeads) * bucket * kHeadDim ||
                vp.size() != static_cast<size_t>(kKvHeads) * bucket * kHeadDim) return 8;
            kv[2 * i].assign(static_cast<size_t>(kKvHeads) * cap * kHeadDim, 0.f);
            kv[2 * i + 1].assign(static_cast<size_t>(kKvHeads) * cap * kHeadDim, 0.f);
            for (int h = 0; h < kKvHeads; ++h) {
                std::memcpy(&kv[2 * i][static_cast<size_t>(h) * cap * kHeadDim],
                            &kp[static_cast<size_t>(h) * bucket * kHeadDim],
                            static_cast<size_t>(n) * kHeadDim * sizeof(float));
                std::memcpy(&kv[2 * i + 1][static_cast<size_t>(h) * cap * kHeadDim],
                            &vp[static_cast<size_t>(h) * bucket * kHeadDim],
                            static_cast<size_t>(n) * kHeadDim * sizeof(float));
            }
        }
        std::vector<float> hidden(kHidden);
        std::memcpy(hidden.data(), &hidden_all[static_cast<size_t>(n - 1) * kHidden],
                    kHidden * sizeof(float));
        const auto t_pre2 = now();
        prefill_ms += ms(t_pre, t_pre2);

        std::vector<std::vector<float>> vae_states(kNumVaeStates);
        for (int i = 0; i < kNumVaeStates; ++i) {
            const size_t sz = static_cast<size_t>(kVaeStateShapes[i][0]) *
                              kVaeStateShapes[i][1] * kVaeStateShapes[i][2];
            vae_states[i].assign(sz, 0.f);
        }
        // previous latent is reset at the start of every utterance/segment (scaled space)
        previous.assign(64, 0.f);

        int frame = 0;
        for (frame = 1; frame <= budget; ++frame) {
            const double stop_prob = softmax_stop_prob(A, hidden.data());
            std::vector<float> noise(64);
            for (auto& v : noise) v = nd(rng);
            const auto td = now();
            const auto& dt_times = args.diffusion_steps == 4 ? A.dit_times4 : A.dit_times;
            const auto& dt_delta = args.diffusion_steps == 4 ? A.dit_delta4 : A.dit_delta;
            const auto& dt_strength = args.diffusion_steps == 4 ? A.dit_strength4 : A.dit_strength;
            const auto& dt_step = args.diffusion_steps == 4 ? A.dit_step4 : A.dit_step;
            if (!M.dit.set("noise", noise) || !M.dit.set("hidden", hidden) ||
                !M.dit.set("previous", previous) ||
                !M.dit.set("times", dt_times) || !M.dit.set("delta", dt_delta) ||
                !M.dit.set("strength", dt_strength) ||
                !M.dit.set("step_condition", dt_step) ||
                !M.dit.set("modulation", modulation)) return 10;
            if (!M.dit.run()) return 10;
            std::vector<float> scaled = M.dit.get("scaled_latent", 64);
            if (scaled.size() != 64) return 10;
            dit_ms += ms(td, now());
            if (ttft < 0) ttft = ms(t_pre, now());

            std::vector<float> unscaled(64);
            for (int i = 0; i < 64; ++i) unscaled[i] = scaled[i] / kScale - kBias;

            const auto tv = now();
            if (!M.vae_dec.set("latent", unscaled)) return 11;
            for (int i = 0; i < kNumVaeStates; ++i)
                if (!M.vae_dec.set("state_in_" + std::to_string(i), vae_states[i])) return 11;
            if (!M.vae_dec.run()) return 11;
            std::vector<float> pcm = M.vae_dec.get("pcm", kHop);
            if (pcm.size() != kHop) return 11;
            for (int i = 0; i < kNumVaeStates; ++i) {
                const size_t sz = static_cast<size_t>(kVaeStateShapes[i][0]) *
                                  kVaeStateShapes[i][1] * kVaeStateShapes[i][2];
                auto o = M.vae_dec.get("state_out_" + std::to_string(i), sz);
                if (o.size() != sz) return 11;
                vae_states[i].swap(o);
            }
            vae_dec_ms += ms(tv, now());
            if (ttfa < 0) ttfa = ms(t_pre, now());

            if (args.stream) {
                if (!writer.write(pcm.data(), pcm.size())) return 15;
            } else {
                all_pcm.insert(all_pcm.end(), pcm.begin(), pcm.end());
            }
            ++total_frames;

            if (stop_prob >= args.stop_threshold && frame >= 1) break;
            if (n + frame >= kMaxPos) break;
            if (frame >= budget) break;

            previous = scaled;
            const auto tdec = now();
            std::vector<float> embed_next(kHidden);
            vae_latent_embed(A, unscaled.data(), embed_next.data());
            const int pos = n + frame - 1;
            std::vector<float> mask(cap + 1, -30.f);
            for (int i = 0; i < pos; ++i) mask[i] = 0.f;
            mask[cap] = 0.f;
            if (!dec_m.set("embed", embed_next) || !dec_m.set("mask_add", mask) ||
                !dec_m.set("cos", &A.qwen_cos[static_cast<size_t>(pos) * 128], 128) ||
                !dec_m.set("sin", &A.qwen_sin[static_cast<size_t>(pos) * 128], 128))
                return 12;
            for (int i = 0; i < kLayers; ++i) {
                if (!dec_m.set("past_k_" + std::to_string(i), kv[2 * i]) ||
                    !dec_m.set("past_v_" + std::to_string(i), kv[2 * i + 1]))
                    return 12;
            }
            if (!dec_m.run()) return 12;
            auto hnext = dec_m.get("hidden", kHidden);
            if (hnext.size() != kHidden) return 12;
            hidden.swap(hnext);
            for (int i = 0; i < kLayers; ++i) {
                auto nk = dec_m.get("new_k_" + std::to_string(i),
                                    static_cast<size_t>(kKvHeads) * kHeadDim);
                auto nv = dec_m.get("new_v_" + std::to_string(i),
                                    static_cast<size_t>(kKvHeads) * kHeadDim);
                if (nk.size() != static_cast<size_t>(kKvHeads) * kHeadDim ||
                    nv.size() != static_cast<size_t>(kKvHeads) * kHeadDim) return 12;
                for (int h = 0; h < kKvHeads; ++h) {
                    std::memcpy(&kv[2 * i][(static_cast<size_t>(h) * cap + pos) * kHeadDim],
                                &nk[static_cast<size_t>(h) * kHeadDim], kHeadDim * sizeof(float));
                    std::memcpy(&kv[2 * i + 1][(static_cast<size_t>(h) * cap + pos) * kHeadDim],
                                &nv[static_cast<size_t>(h) * kHeadDim], kHeadDim * sizeof(float));
                }
            }
            dec_ms += ms(tdec, now());
        }
        const auto t_seg_end = now();
        ar_ms += ms(t_pre2, t_seg_end);
        synth_ms += ms(t_pre, t_seg_end);
    }

    const auto t_end = now();
    const double total_ms = ms(t0, t_end);
    synth_ms += mod_ms;
    const double audio_seconds = total_frames * (double)kHop / kSampleRate;
    const double rtf = (synth_ms / 1000.0) / std::max(audio_seconds, 1e-6);
    const double reg_ms = ms(t0, t_ref);
    if (args.stream) {
        if (!writer.close()) return 15;
    } else if (!hojo::write_wav(args.output, all_pcm, kSampleRate)) {
        return 15;
    }
    // write disk cache after timing so cold TTFA/total are not polluted by NFS
    bool cache_written = false;
    if (!ref_cached && !cache_file.empty()) {
        make_dir(args.ref_cache);
        cache_written = write_ref_cache(cache_file, n_lat, latent, spk);
    }
    std::printf("[hojo] audio=%.3fs total=%.3fs synth=%.3fs rtf=%.3f ttft=%.3fs ttfa=%.3fs "
                "frames=%d prompt=%d prefill=%d kv=%d ref=%s steps=%d norm=%d segments=%zu cache_written=%d\n",
                audio_seconds, total_ms / 1000.0, synth_ms / 1000.0, rtf,
                (ttft < 0 ? 0.0 : ttft / 1000.0), (ttfa < 0 ? 0.0 : ttfa / 1000.0),
                total_frames, first_prompt, first_bucket, first_cap,
                ref_cached ? "cached" : "encoded", args.diffusion_steps,
                args.normalize_ref ? 1 : 0, segments.size(), cache_written ? 1 : 0);
    std::printf("[hojo] reg=%.1fms ref_vae=%.1fms speaker=%.1fms prompt=%.1fms prefill=%.1fms "
                "mod=%.1fms ar=%.1fms dit=%.1fms lm_dec=%.1fms vae_dec=%.1fms\n",
                reg_ms, ref_vae_ms, spk_ms, prompt_ms, prefill_ms, mod_ms, ar_ms, dit_ms, dec_ms, vae_dec_ms);
    std::printf("saved %s\n", args.output.c_str());
    return 0;
}
