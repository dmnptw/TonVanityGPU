#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <openssl/evp.h>
#include <openssl/rand.h>
#include <openssl/sha.h>

#include "cuda_ed25519/fe.cu"
#include "cuda_ed25519/ge.cu"
#include "cuda_ed25519/sha512.cu"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr const char* kWalletV4R2CodeBocBase64 =
    "te6ccgECFAEAAtQAART/APSkE/S88sgLAQIBIAIDAgFIBAUE+PKDCNcYINMf0x/THwL4I7vyZO1E0NMf0x/T//QE0VFDuvKhUVG68qIF+QFUEGT5EPKj+AAkpMjLH1JAyx9SMMv/UhD0AMntVPgPAdMHIcAAn2xRkyDXSpbTB9QC+wDoMOAhwAHjACHAAuMAAcADkTDjDQOkyMsfEssfy/8QERITAubQAdDTAyFxsJJfBOAi10nBIJJfBOAC0x8hghBwbHVnvSKCEGRzdHK9sJJfBeAD+kAwIPpEAcjKB8v/ydDtRNCBAUDXIfQEMFyBAQj0Cm+hMbOSXwfgBdM/yCWCEHBsdWe6kjgw4w0DghBkc3RyupJfBuMNBgcCASAICQB4AfoA9AQw+CdvIjBQCqEhvvLgUIIQcGx1Z4MesXCAGFAEywUmzxZY+gIZ9ADLaRfLH1Jgyz8gyYBA+wAGAIpQBIEBCPRZMO1E0IEBQNcgyAHPFvQAye1UAXKwjiOCEGRzdHKDHrFwgBhQBcsFUAPPFiP6AhPLassfyz/JgED7AJJfA+ICASAKCwBZvSQrb2omhAgKBrkPoCGEcNQICEekk30pkQzmkD6f+YN4EoAbeBAUiYcVnzGEAgFYDA0AEbjJftRNDXCx+AA9sp37UTQgQFA1yH0BDACyMoHy//J0AGBAQj0Cm+hMYAIBIA4PABmtznaiaEAga5Drhf/AABmvHfaiaEAQa5DrhY/AAG7SB/oA1NQi+QAFyMoHFcv/ydB3dIAYyMsFywIizxZQBfoCFMtrEszMyXP7AMhAFIEBCPRR8qcCAHCBAQjXGPoA0z/IVCBHgQEI9FHyp4IQbm90ZXB0gBjIywXLAlAGzxZQBPoCFMtqEssfyz/Jc/sAAgBsgQEI1xj6ANM/MFIkgQEI9Fnyp4IQZHN0cnB0gBjIywXLAlAFzxZQA/oCE8tqyx8Syz/Jc/sAAAr0AMntVA==";

constexpr uint32_t kWalletIdBase = 698983191U;
constexpr uint8_t kFriendlyTagNonBounceable = 0x51;  // UQ...
constexpr int kUserFriendlyLen = 48;
constexpr int kMaxPrefixLen = 46;  // after UQ
constexpr int kMaxSuffixLen = 48;  // full user-friendly tail

__device__ __constant__ uint8_t d_code_hash[32];
__device__ __constant__ uint16_t d_code_depth;
__device__ __constant__ char d_prefix[kMaxPrefixLen];
__device__ __constant__ int d_prefix_len;
__device__ __constant__ char d_suffix[kMaxSuffixLen];
__device__ __constant__ int d_suffix_len;
__device__ __constant__ uint32_t d_sha256_k[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
    0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
    0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

inline void check_cuda(cudaError_t rc, const char* where) {
    if (rc != cudaSuccess) {
        std::ostringstream oss;
        oss << where << ": " << cudaGetErrorString(rc);
        throw std::runtime_error(oss.str());
    }
}

void sha256_bytes(const uint8_t* msg, size_t len, uint8_t out[32]) {
    unsigned int out_len = 0;
    if (EVP_Digest(msg, len, out, &out_len, EVP_sha256(), nullptr) != 1 || out_len != 32) {
        throw std::runtime_error("EVP_Digest(SHA-256) failed");
    }
}

uint16_t crc16_ton(const uint8_t* data, size_t len) {
    const uint16_t poly = 0x1021;
    uint32_t reg = 0;
    for (size_t i = 0; i < len + 2; i++) {
        uint8_t byte = (i < len) ? data[i] : 0;
        uint8_t mask = 0x80;
        while (mask > 0) {
            reg <<= 1;
            if (byte & mask) {
                reg += 1;
            }
            mask >>= 1;
            if (reg > 0xFFFF) {
                reg &= 0xFFFF;
                reg ^= poly;
            }
        }
    }
    return static_cast<uint16_t>(reg);
}

std::string bytes_to_hex(const uint8_t* data, size_t len) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (size_t i = 0; i < len; i++) {
        oss << std::setw(2) << static_cast<unsigned>(data[i]);
    }
    return oss.str();
}

std::string base64url_encode(const uint8_t* data, size_t len) {
    static constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    if ((len % 3) != 0) {
        throw std::runtime_error("base64url_encode expects length divisible by 3");
    }
    std::string out;
    out.resize((len / 3) * 4);
    size_t j = 0;
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8) |
                     static_cast<uint32_t>(data[i + 2]);
        out[j++] = alphabet[(v >> 18) & 0x3F];
        out[j++] = alphabet[(v >> 12) & 0x3F];
        out[j++] = alphabet[(v >> 6) & 0x3F];
        out[j++] = alphabet[v & 0x3F];
    }
    return out;
}

bool is_valid_base64url_prefix(const std::string& s) {
    for (char c : s) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_';
        if (!ok) {
            return false;
        }
    }
    return true;
}

std::vector<uint8_t> base64_decode(const std::string& in) {
    std::string s = in;
    size_t pad = (4 - (s.size() % 4)) % 4;
    s.append(pad, '=');

    std::vector<uint8_t> out((s.size() / 4) * 3);
    int decoded = EVP_DecodeBlock(out.data(),
                                  reinterpret_cast<const unsigned char*>(s.data()),
                                  static_cast<int>(s.size()));
    if (decoded < 0) {
        throw std::runtime_error("Failed to decode base64");
    }
    size_t real = static_cast<size_t>(decoded);
    if (!s.empty() && s[s.size() - 1] == '=') real--;
    if (s.size() >= 2 && s[s.size() - 2] == '=') real--;
    out.resize(real);
    return out;
}

struct BocCell {
    uint8_t d1;
    uint8_t d2;
    std::vector<uint8_t> data_padded;
    std::vector<uint32_t> refs;
    uint8_t level_mask;
    bool exotic;
    uint8_t hash_count;
};

struct CellHashDepth {
    std::array<uint8_t, 32> hash{};
    uint16_t depth{0};
    uint8_t mask{0};
};

uint8_t hashes_count_from_mask(uint8_t mask) {
    uint8_t n = 0;
    for (int i = 0; i < 3; i++) {
        n += (mask & 1);
        mask >>= 1;
    }
    return n + 1;
}

CellHashDepth compute_cell_hash_depth(const std::vector<BocCell>& cells,
                                      const std::vector<CellHashDepth>& done,
                                      size_t idx) {
    const BocCell& c = cells[idx];
    if ((c.level_mask != 0) || c.exotic) {
        throw std::runtime_error(
            "Unexpected non-ordinary/leveled cell in wallet code BOC");
    }

    CellHashDepth out;
    uint16_t depth = 0;
    for (uint32_t r : c.refs) {
        depth = std::max<uint16_t>(depth, done[r].depth);
    }
    if (!c.refs.empty()) {
        depth = static_cast<uint16_t>(depth + 1);
    }
    out.depth = depth;
    out.mask = 0;

    std::vector<uint8_t> repr;
    repr.reserve(2 + c.data_padded.size() + c.refs.size() * (2 + 32));
    repr.push_back(static_cast<uint8_t>(c.refs.size()));
    repr.push_back(c.d2);
    repr.insert(repr.end(), c.data_padded.begin(), c.data_padded.end());
    for (uint32_t r : c.refs) {
        repr.push_back(static_cast<uint8_t>(done[r].depth >> 8));
        repr.push_back(static_cast<uint8_t>(done[r].depth & 0xFF));
    }
    for (uint32_t r : c.refs) {
        repr.insert(repr.end(), done[r].hash.begin(), done[r].hash.end());
    }

    sha256_bytes(repr.data(), repr.size(), out.hash.data());
    return out;
}

void parse_wallet_code_hash_depth(std::array<uint8_t, 32>& code_hash,
                                  uint16_t& code_depth) {
    std::vector<uint8_t> boc = base64_decode(kWalletV4R2CodeBocBase64);
    if (boc.size() < 16) {
        throw std::runtime_error("Invalid BOC length");
    }

    auto read_be = [&](size_t& pos, int bytes) -> uint64_t {
        if (pos + static_cast<size_t>(bytes) > boc.size()) {
            throw std::runtime_error("BOC header overflow");
        }
        uint64_t v = 0;
        for (int i = 0; i < bytes; i++) {
            v = (v << 8) | boc[pos++];
        }
        return v;
    };

    size_t pos = 0;
    uint32_t magic = static_cast<uint32_t>(read_be(pos, 4));
    if (magic != 0xB5EE9C72U) {
        throw std::runtime_error("Unsupported BOC magic");
    }
    uint8_t flags = static_cast<uint8_t>(read_be(pos, 1));
    bool has_idx = (flags & 0x80) != 0;
    bool has_crc32c = (flags & 0x40) != 0;
    uint8_t size_bytes = flags & 0x07;
    uint8_t off_bytes = static_cast<uint8_t>(read_be(pos, 1));
    if (size_bytes == 0 || off_bytes == 0) {
        throw std::runtime_error("Invalid BOC size/off bytes");
    }

    uint32_t cells = static_cast<uint32_t>(read_be(pos, size_bytes));
    uint32_t roots = static_cast<uint32_t>(read_be(pos, size_bytes));
    (void)read_be(pos, size_bytes);  // absent
    uint64_t total_cell_size = read_be(pos, off_bytes);

    if (roots != 1) {
        throw std::runtime_error("Expected single root in wallet code BOC");
    }
    uint32_t root_idx = static_cast<uint32_t>(read_be(pos, size_bytes));
    if (root_idx >= cells) {
        throw std::runtime_error("Invalid root index in BOC");
    }

    if (has_idx) {
        size_t idx_size = static_cast<size_t>(cells) * off_bytes;
        if (pos + idx_size > boc.size()) {
            throw std::runtime_error("BOC index overflow");
        }
        pos += idx_size;
    }

    if (pos + total_cell_size > boc.size()) {
        throw std::runtime_error("BOC cell data overflow");
    }
    std::vector<uint8_t> cell_data(boc.begin() + static_cast<std::ptrdiff_t>(pos),
                                   boc.begin() + static_cast<std::ptrdiff_t>(pos + total_cell_size));
    pos += total_cell_size;

    if (has_crc32c) {
        if (pos + 4 > boc.size()) {
            throw std::runtime_error("Missing BOC CRC32C");
        }
        pos += 4;
    }

    if (pos != boc.size()) {
        throw std::runtime_error("Unexpected trailing data in BOC");
    }

    std::vector<BocCell> parsed;
    parsed.reserve(cells);
    size_t cpos = 0;
    for (uint32_t i = 0; i < cells; i++) {
        if (cpos + 2 > cell_data.size()) {
            throw std::runtime_error("Cell descriptor overflow");
        }
        BocCell c{};
        c.d1 = cell_data[cpos++];
        c.d2 = cell_data[cpos++];
        uint8_t refs_count = c.d1 & 0x07;
        c.exotic = (c.d1 & 0x08) != 0;
        bool has_hashes = (c.d1 & 0x10) != 0;
        c.level_mask = c.d1 >> 5;
        c.hash_count = hashes_count_from_mask(c.level_mask);

        size_t hash_skip = has_hashes ? static_cast<size_t>(c.hash_count) * (32 + 2) : 0;
        if (cpos + hash_skip > cell_data.size()) {
            throw std::runtime_error("Cell hashes overflow");
        }
        cpos += hash_skip;

        size_t data_bytes = (c.d2 + 1) / 2;
        if (cpos + data_bytes > cell_data.size()) {
            throw std::runtime_error("Cell bits overflow");
        }
        c.data_padded.assign(cell_data.begin() + static_cast<std::ptrdiff_t>(cpos),
                             cell_data.begin() + static_cast<std::ptrdiff_t>(cpos + data_bytes));
        cpos += data_bytes;

        c.refs.resize(refs_count);
        for (uint8_t r = 0; r < refs_count; r++) {
            if (cpos + size_bytes > cell_data.size()) {
                throw std::runtime_error("Cell refs overflow");
            }
            uint32_t ref = 0;
            for (uint8_t b = 0; b < size_bytes; b++) {
                ref = (ref << 8) | cell_data[cpos++];
            }
            if (ref >= cells) {
                throw std::runtime_error("Invalid ref index");
            }
            c.refs[r] = ref;
        }

        parsed.push_back(std::move(c));
    }

    if (cpos != cell_data.size()) {
        throw std::runtime_error("Cell stream not fully consumed");
    }

    std::vector<CellHashDepth> done(cells);
    for (int64_t i = static_cast<int64_t>(cells) - 1; i >= 0; --i) {
        done[static_cast<size_t>(i)] =
            compute_cell_hash_depth(parsed, done, static_cast<size_t>(i));
    }

    code_hash = done[root_idx].hash;
    code_depth = done[root_idx].depth;

    static constexpr char kOfficialV4R2CodeHashHex[] =
        "feb5ff6820e2ff0d9483e7e0d62c817d846789fb4ae580c878866d959dabd5c0";
    if (bytes_to_hex(code_hash.data(), code_hash.size()) != kOfficialV4R2CodeHashHex) {
        throw std::runtime_error(
            "Computed Wallet V4R2 code hash mismatch with official value");
    }
}

struct AddressInfo {
    std::array<uint8_t, 32> hash{};
    std::string raw;
    std::string friendly;
};

AddressInfo build_v4r2_address(const uint8_t pub[32],
                               const std::array<uint8_t, 32>& code_hash,
                               uint16_t code_depth,
                               uint32_t wallet_id,
                               int8_t workchain) {
    (void)code_depth;  // depth is used in root cell hash below
    std::array<uint8_t, 43> data_repr{};
    data_repr[0] = 0x00;
    data_repr[1] = 0x51;
    // seqno = 0 (already zeroed at [2..5])
    data_repr[6] = static_cast<uint8_t>((wallet_id >> 24) & 0xFF);
    data_repr[7] = static_cast<uint8_t>((wallet_id >> 16) & 0xFF);
    data_repr[8] = static_cast<uint8_t>((wallet_id >> 8) & 0xFF);
    data_repr[9] = static_cast<uint8_t>(wallet_id & 0xFF);
    std::memcpy(data_repr.data() + 10, pub, 32);
    data_repr[42] = 0x40;  // plugins dict bit 0 + top-up bit

    std::array<uint8_t, 32> data_hash{};
    sha256_bytes(data_repr.data(), data_repr.size(), data_hash.data());

    std::array<uint8_t, 71> root_repr{};
    root_repr[0] = 0x02;  // refs=2
    root_repr[1] = 0x01;  // 5 bits
    root_repr[2] = 0x34;  // bits: 0 0 1 1 0 + top-up
    root_repr[3] = static_cast<uint8_t>(code_depth >> 8);
    root_repr[4] = static_cast<uint8_t>(code_depth & 0xFF);
    root_repr[5] = 0x00;
    root_repr[6] = 0x00;
    std::memcpy(root_repr.data() + 7, code_hash.data(), 32);
    std::memcpy(root_repr.data() + 39, data_hash.data(), 32);

    AddressInfo out;
    sha256_bytes(root_repr.data(), root_repr.size(), out.hash.data());

    std::array<uint8_t, 36> friendly_bytes{};
    friendly_bytes[0] = kFriendlyTagNonBounceable;
    friendly_bytes[1] = static_cast<uint8_t>(workchain);
    std::memcpy(friendly_bytes.data() + 2, out.hash.data(), 32);
    uint16_t crc = crc16_ton(friendly_bytes.data(), 34);
    friendly_bytes[34] = static_cast<uint8_t>(crc >> 8);
    friendly_bytes[35] = static_cast<uint8_t>(crc & 0xFF);

    out.raw = std::to_string(static_cast<int>(workchain)) + ":" +
              bytes_to_hex(out.hash.data(), out.hash.size());
    out.friendly = base64url_encode(friendly_bytes.data(), friendly_bytes.size());
    return out;
}

struct Config {
    std::string prefix;
    std::string suffix;
    bool benchmark = false;
    int benchmark_seconds = 10;
    int batch_size = 65536;
    int cpu_threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    int progress_million = 1;
    std::string out_file = "found_wallet_v4r2.txt";
};

Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next_value = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("Missing value for ") + name);
            }
            return argv[++i];
        };
        if (a == "--prefix") {
            cfg.prefix = next_value("--prefix");
        } else if (a == "--suffix") {
            cfg.suffix = next_value("--suffix");
        } else if (a == "--benchmark") {
            cfg.benchmark = true;
        } else if (a == "--benchmark-seconds") {
            cfg.benchmark_seconds = std::stoi(next_value("--benchmark-seconds"));
        } else if (a == "--batch-size") {
            cfg.batch_size = std::stoi(next_value("--batch-size"));
        } else if (a == "--cpu-threads") {
            cfg.cpu_threads = std::stoi(next_value("--cpu-threads"));
        } else if (a == "--progress-million") {
            cfg.progress_million = std::stoi(next_value("--progress-million"));
        } else if (a == "--output") {
            cfg.out_file = next_value("--output");
        } else if (a == "--help" || a == "-h") {
            std::cout
                << "TON Wallet V4R2 vanity generator (CUDA)\n"
                << "Usage:\n"
                << "  ton_vanity_v4r2 --prefix ABC [options]\n"
                << "  ton_vanity_v4r2 --prefix ABC --suffix xyz [options]\n"
                << "  ton_vanity_v4r2 --benchmark [options]\n\n"
                << "Options:\n"
                << "  --prefix <str>             Base64url prefix after UQ\n"
                << "  --suffix <str>             Base64url suffix at end of address\n"
                << "  --benchmark                Benchmark mode (no stop on prefix)\n"
                << "  --benchmark-seconds <n>    Benchmark duration (default: 10)\n"
                << "  --batch-size <n>           Keys per batch (default: 65536)\n"
                << "  --cpu-threads <n>          Deprecated (kept for compatibility)\n"
                << "  --progress-million <n>     Log every N million attempts\n"
                << "  --output <file>            Output file for found wallet\n";
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + a);
        }
    }

    if (!cfg.benchmark && cfg.prefix.empty()) {
        throw std::runtime_error("Use --prefix/--suffix or --benchmark");
    }
    if (!is_valid_base64url_prefix(cfg.prefix) ||
        !is_valid_base64url_prefix(cfg.suffix)) {
        throw std::runtime_error("Prefix/suffix must contain only base64url chars [A-Za-z0-9_-]");
    }
    if (cfg.prefix.size() > static_cast<size_t>(kMaxPrefixLen)) {
        throw std::runtime_error("Prefix is too long: max 46 characters after UQ");
    }
    if (cfg.suffix.size() > static_cast<size_t>(kMaxSuffixLen)) {
        throw std::runtime_error("Suffix is too long: max 48 characters");
    }
    if (cfg.batch_size <= 0) {
        throw std::runtime_error("batch-size must be > 0");
    }
    if (cfg.cpu_threads <= 0) {
        throw std::runtime_error("cpu-threads must be > 0");
    }
    if (cfg.progress_million <= 0) {
        throw std::runtime_error("progress-million must be > 0");
    }
    if (cfg.benchmark_seconds <= 0) {
        throw std::runtime_error("benchmark-seconds must be > 0");
    }

    return cfg;
}

__global__ void init_rng_states(curandStatePhilox4_32_10_t* states,
                                uint64_t seed,
                                int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    curand_init(seed, i, 0, &states[i]);
}

__device__ inline uint32_t d_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

__device__ void d_sha256(const uint8_t* msg, int len, uint8_t out[32]) {
    uint32_t h[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    uint8_t blocks[128] = {0};
    int nblocks = (len < 56) ? 1 : 2;
    int total = nblocks * 64;
    for (int i = 0; i < len; i++) {
        blocks[i] = msg[i];
    }
    blocks[len] = 0x80;
    uint64_t bit_len = static_cast<uint64_t>(len) * 8;
    for (int i = 0; i < 8; i++) {
        blocks[total - 1 - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFF);
    }

    for (int b = 0; b < nblocks; b++) {
        uint32_t w[64];
        const uint8_t* blk = blocks + b * 64;
        for (int t = 0; t < 16; t++) {
            w[t] = (static_cast<uint32_t>(blk[t * 4]) << 24) |
                   (static_cast<uint32_t>(blk[t * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(blk[t * 4 + 2]) << 8) |
                   static_cast<uint32_t>(blk[t * 4 + 3]);
        }
        for (int t = 16; t < 64; t++) {
            uint32_t s0 = d_rotr32(w[t - 15], 7) ^ d_rotr32(w[t - 15], 18) ^ (w[t - 15] >> 3);
            uint32_t s1 = d_rotr32(w[t - 2], 17) ^ d_rotr32(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }

        uint32_t a = h[0], b2 = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], h2 = h[7];
        for (int t = 0; t < 64; t++) {
            uint32_t S1 = d_rotr32(e, 6) ^ d_rotr32(e, 11) ^ d_rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = h2 + S1 + ch + d_sha256_k[t] + w[t];
            uint32_t S0 = d_rotr32(a, 2) ^ d_rotr32(a, 13) ^ d_rotr32(a, 22);
            uint32_t maj = (a & b2) ^ (a & c) ^ (b2 & c);
            uint32_t temp2 = S0 + maj;

            h2 = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b2;
            b2 = a;
            a = temp1 + temp2;
        }
        h[0] += a;
        h[1] += b2;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += h2;
    }

    for (int i = 0; i < 8; i++) {
        out[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFF);
        out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFF);
        out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFF);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFF);
    }
}

__device__ uint16_t d_crc16_ton(const uint8_t* data, int len) {
    const uint16_t poly = 0x1021;
    uint32_t reg = 0;
    for (int i = 0; i < len + 2; i++) {
        uint8_t byte = (i < len) ? data[i] : 0;
        uint8_t mask = 0x80;
        while (mask > 0) {
            reg <<= 1;
            if (byte & mask) {
                reg += 1;
            }
            mask >>= 1;
            if (reg > 0xFFFF) {
                reg &= 0xFFFF;
                reg ^= poly;
            }
        }
    }
    return static_cast<uint16_t>(reg);
}

__device__ inline char b64url_digit(uint8_t idx) {
    if (idx < 26) return static_cast<char>('A' + idx);
    if (idx < 52) return static_cast<char>('a' + (idx - 26));
    if (idx < 62) return static_cast<char>('0' + (idx - 52));
    if (idx == 62) return '-';
    return '_';
}

__global__ void check_prefix_kernel(curandStatePhilox4_32_10_t* states,
                                    int count,
                                    int* found_idx,
                                    uint8_t* match_seed,
                                    uint8_t* match_pub) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    curandStatePhilox4_32_10_t local = states[i];
    uint8_t seed[32];
    for (int j = 0; j < 32; j += 4) {
        uint32_t r = curand(&local);
        seed[j + 0] = static_cast<uint8_t>(r & 0xFF);
        seed[j + 1] = static_cast<uint8_t>((r >> 8) & 0xFF);
        seed[j + 2] = static_cast<uint8_t>((r >> 16) & 0xFF);
        seed[j + 3] = static_cast<uint8_t>((r >> 24) & 0xFF);
    }
    states[i] = local;

    uint8_t pub[32];
    uint8_t extsk[64];
    ge_p3 A;
    sha512(seed, 32, extsk);
    extsk[0] &= 248;
    extsk[31] &= 63;
    extsk[31] |= 64;
    ge_scalarmult_base(&A, extsk);
    ge_p3_tobytes(pub, &A);

    uint8_t data_repr[43] = {0};
    data_repr[1] = 0x51;
    data_repr[6] = static_cast<uint8_t>((kWalletIdBase >> 24) & 0xFF);
    data_repr[7] = static_cast<uint8_t>((kWalletIdBase >> 16) & 0xFF);
    data_repr[8] = static_cast<uint8_t>((kWalletIdBase >> 8) & 0xFF);
    data_repr[9] = static_cast<uint8_t>(kWalletIdBase & 0xFF);
    for (int j = 0; j < 32; j++) data_repr[10 + j] = pub[j];
    data_repr[42] = 0x40;

    uint8_t data_hash[32];
    d_sha256(data_repr, 43, data_hash);

    uint8_t root_repr[71];
    root_repr[0] = 0x02;
    root_repr[1] = 0x01;
    root_repr[2] = 0x34;
    root_repr[3] = static_cast<uint8_t>(d_code_depth >> 8);
    root_repr[4] = static_cast<uint8_t>(d_code_depth & 0xFF);
    root_repr[5] = 0x00;
    root_repr[6] = 0x00;
    for (int j = 0; j < 32; j++) root_repr[7 + j] = d_code_hash[j];
    for (int j = 0; j < 32; j++) root_repr[39 + j] = data_hash[j];

    uint8_t addr_hash[32];
    d_sha256(root_repr, 71, addr_hash);

    uint8_t friendly_bytes[36];
    friendly_bytes[0] = kFriendlyTagNonBounceable;
    friendly_bytes[1] = 0x00;
    for (int j = 0; j < 32; j++) friendly_bytes[2 + j] = addr_hash[j];
    uint16_t crc = d_crc16_ton(friendly_bytes, 34);
    friendly_bytes[34] = static_cast<uint8_t>(crc >> 8);
    friendly_bytes[35] = static_cast<uint8_t>(crc & 0xFF);

    char uf[kUserFriendlyLen];
    int out = 0;
    for (int j = 0; j < 36; j += 3) {
        uint32_t v = (static_cast<uint32_t>(friendly_bytes[j]) << 16) |
                     (static_cast<uint32_t>(friendly_bytes[j + 1]) << 8) |
                     static_cast<uint32_t>(friendly_bytes[j + 2]);
        uf[out++] = b64url_digit((v >> 18) & 0x3F);
        uf[out++] = b64url_digit((v >> 12) & 0x3F);
        uf[out++] = b64url_digit((v >> 6) & 0x3F);
        uf[out++] = b64url_digit(v & 0x3F);
    }

    if (uf[0] != 'U' || uf[1] != 'Q') return;
    for (int j = 0; j < d_prefix_len; j++) {
        if (uf[2 + j] != d_prefix[j]) return;
    }
    for (int j = 0; j < d_suffix_len; j++) {
        if (uf[kUserFriendlyLen - d_suffix_len + j] != d_suffix[j]) return;
    }
    int old = atomicCAS(found_idx, -1, i);
    if (old == -1) {
        for (int j = 0; j < 32; j++) {
            match_seed[j] = seed[j];
            match_pub[j] = pub[j];
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Config cfg = parse_args(argc, argv);
        (void)cfg.cpu_threads;

        std::array<uint8_t, 32> code_hash{};
        uint16_t code_depth = 0;
        parse_wallet_code_hash_depth(code_hash, code_depth);

        check_cuda(cudaMemcpyToSymbol(d_code_hash, code_hash.data(), code_hash.size()),
                   "cudaMemcpyToSymbol(d_code_hash)");
        check_cuda(cudaMemcpyToSymbol(d_code_depth, &code_depth, sizeof(code_depth)),
                   "cudaMemcpyToSymbol(d_code_depth)");
        int prefix_len = static_cast<int>(cfg.prefix.size());
        check_cuda(cudaMemcpyToSymbol(d_prefix_len, &prefix_len, sizeof(prefix_len)),
                   "cudaMemcpyToSymbol(d_prefix_len)");
        if (!cfg.prefix.empty()) {
            check_cuda(cudaMemcpyToSymbol(d_prefix, cfg.prefix.data(), cfg.prefix.size()),
                       "cudaMemcpyToSymbol(d_prefix)");
        }
        int suffix_len = static_cast<int>(cfg.suffix.size());
        check_cuda(cudaMemcpyToSymbol(d_suffix_len, &suffix_len, sizeof(suffix_len)),
                   "cudaMemcpyToSymbol(d_suffix_len)");
        if (!cfg.suffix.empty()) {
            check_cuda(cudaMemcpyToSymbol(d_suffix, cfg.suffix.data(), cfg.suffix.size()),
                       "cudaMemcpyToSymbol(d_suffix)");
        }

        std::cout << "TON Wallet V4R2 vanity generator (CUDA)\n";
        std::cout << "Prefix after UQ: " << cfg.prefix << "\n";
        std::cout << "Suffix at end: " << cfg.suffix << "\n";
        std::cout << "Batch size: " << cfg.batch_size
                  << ", progress every " << cfg.progress_million << "M attempts\n";
        std::cout << "Wallet code depth: " << code_depth << ", code hash: "
                  << bytes_to_hex(code_hash.data(), code_hash.size()) << "\n";

        curandStatePhilox4_32_10_t* d_states = nullptr;
        int* d_found = nullptr;
        uint8_t* d_match_seed = nullptr;
        uint8_t* d_match_pub = nullptr;
        check_cuda(cudaMalloc(&d_states, static_cast<size_t>(cfg.batch_size) * sizeof(curandStatePhilox4_32_10_t)),
                   "cudaMalloc(d_states)");
        check_cuda(cudaMalloc(&d_found, sizeof(int)), "cudaMalloc(d_found)");
        check_cuda(cudaMalloc(&d_match_seed, 32), "cudaMalloc(d_match_seed)");
        check_cuda(cudaMalloc(&d_match_pub, 32), "cudaMalloc(d_match_pub)");

        int threads = 256;
        int blocks = (cfg.batch_size + threads - 1) / threads;
        uint64_t rng_seed = 0;
        if (RAND_bytes(reinterpret_cast<unsigned char*>(&rng_seed), sizeof(rng_seed)) != 1) {
            throw std::runtime_error("RAND_bytes failed for RNG seed");
        }
        init_rng_states<<<blocks, threads>>>(d_states, rng_seed, cfg.batch_size);
        check_cuda(cudaGetLastError(), "init_rng_states launch");
        check_cuda(cudaDeviceSynchronize(), "init_rng_states sync");

        auto t0 = std::chrono::steady_clock::now();
        uint64_t attempts = 0;
        uint64_t next_log = static_cast<uint64_t>(cfg.progress_million) * 1000000ULL;
        int found_index_global = -1;

        while (true) {
            int init_idx = -1;
            check_cuda(cudaMemcpy(d_found, &init_idx, sizeof(int), cudaMemcpyHostToDevice),
                       "cudaMemcpy H2D found init");

            check_prefix_kernel<<<blocks, threads>>>(d_states, cfg.batch_size, d_found,
                                                     d_match_seed, d_match_pub);
            check_cuda(cudaGetLastError(), "check_prefix_kernel launch");
            check_cuda(cudaDeviceSynchronize(), "check_prefix_kernel sync");

            int found_idx = -1;
            check_cuda(cudaMemcpy(&found_idx, d_found, sizeof(int), cudaMemcpyDeviceToHost),
                       "cudaMemcpy D2H found");

            attempts += static_cast<uint64_t>(cfg.batch_size);
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - t0).count();

            if (attempts >= next_log) {
                double speed = (elapsed > 0.0) ? (static_cast<double>(attempts) / elapsed) : 0.0;
                std::cout << "[progress] attempts=" << attempts
                          << " speed=" << static_cast<uint64_t>(speed) << " addr/s\n";
                next_log += static_cast<uint64_t>(cfg.progress_million) * 1000000ULL;
            }

            if (cfg.benchmark) {
                if (elapsed >= cfg.benchmark_seconds) {
                    double speed = static_cast<double>(attempts) / elapsed;
                    std::cout << "[benchmark] attempts=" << attempts
                              << " elapsed=" << elapsed << " sec"
                              << " speed=" << static_cast<uint64_t>(speed) << " addr/s\n";
                    break;
                }
                continue;
            }

            if (found_idx >= 0) {
                found_index_global = found_idx;
                auto done = std::chrono::steady_clock::now();
                double total_sec = std::chrono::duration<double>(done - t0).count();
                double speed = static_cast<double>(attempts) / total_sec;

                std::array<uint8_t, 32> seed{};
                std::array<uint8_t, 32> pub{};
                std::array<uint8_t, 64> prv{};
                check_cuda(cudaMemcpy(seed.data(), d_match_seed, 32, cudaMemcpyDeviceToHost),
                           "cudaMemcpy D2H match seed");
                check_cuda(cudaMemcpy(pub.data(), d_match_pub, 32, cudaMemcpyDeviceToHost),
                           "cudaMemcpy D2H match pub");
                std::memcpy(prv.data(), seed.data(), 32);
                std::memcpy(prv.data() + 32, pub.data(), 32);

                AddressInfo addr = build_v4r2_address(pub.data(), code_hash, code_depth,
                                                      kWalletIdBase, 0);

                std::cout << "\n[FOUND]\n";
                std::cout << "seed_bytes_hex: " << bytes_to_hex(seed.data(), 32) << "\n";
                std::cout << "private_key_hex (64b seed||pub): " << bytes_to_hex(prv.data(), 64) << "\n";
                std::cout << "public_key_hex: " << bytes_to_hex(pub.data(), 32) << "\n";
                std::cout << "raw_address: " << addr.raw << "\n";
                std::cout << "user_friendly: " << addr.friendly << "\n";
                std::cout << "search_time_sec: " << total_sec << "\n";
                std::cout << "speed_addr_per_sec: " << static_cast<uint64_t>(speed) << "\n";

                std::ofstream fout(cfg.out_file, std::ios::out | std::ios::trunc);
                if (!fout) {
                    throw std::runtime_error("Failed to open output file: " + cfg.out_file);
                }
                fout << "seed_bytes_hex=" << bytes_to_hex(seed.data(), 32) << "\n";
                fout << "private_key_hex_64=" << bytes_to_hex(prv.data(), 64) << "\n";
                fout << "public_key_hex=" << bytes_to_hex(pub.data(), 32) << "\n";
                fout << "raw_address=" << addr.raw << "\n";
                fout << "user_friendly=" << addr.friendly << "\n";
                fout << "search_time_sec=" << total_sec << "\n";
                fout << "speed_addr_per_sec=" << static_cast<uint64_t>(speed) << "\n";
                fout << "attempts=" << attempts << "\n";
                fout << "prefix_after_UQ=" << cfg.prefix << "\n";
                fout << "suffix_at_end=" << cfg.suffix << "\n";
                fout.close();

                std::cout << "Saved to: " << cfg.out_file << "\n";
                break;
            }
        }

        if (d_states) cudaFree(d_states);
        if (d_found) cudaFree(d_found);
        if (d_match_seed) cudaFree(d_match_seed);
        if (d_match_pub) cudaFree(d_match_pub);

        if (!cfg.benchmark && found_index_global < 0) {
            return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
