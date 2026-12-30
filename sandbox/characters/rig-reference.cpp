// SPDX-License-Identifier: Apache-2.0
// Independent offline test oracle. Build against a private checkout of
// EpicGames/OpenRigLogic. This file is never part of a game or asset build.
#include <dna/BinaryStreamReader.h>
#include <riglogic/riglogic/RigInstance.h>
#include <riglogic/riglogic/RigLogic.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

static void sample(const dna::Reader& data, std::ofstream& out) {
    using Rig = std::unique_ptr<rl4::RigLogic, decltype(&rl4::RigLogic::destroy)>;
    using Instance = std::unique_ptr<rl4::RigInstance, decltype(&rl4::RigInstance::destroy)>;
    rl4::Configuration config;
    config.calculationType = rl4::CalculationType::Scalar;
    config.floatingPointType = rl4::FloatingPointType::Float;
    Rig rig(rl4::RigLogic::create(&data, config), &rl4::RigLogic::destroy);
    if (!rig) throw std::runtime_error("failed to construct rig");

    std::vector<unsigned> scalars, rotations;
    for (unsigned i = 0; i < data.getRawControlCount(); ++i) {
        const auto name = data.getRawControlName(i);
        if (std::string_view(name.data(), name.size()).ends_with(".qx")) {
            if (i + 3 >= data.getRawControlCount()) throw std::runtime_error("short driver");
            rotations.push_back(i);
            i += 3;
        } else {
            scalars.push_back(i);
        }
    }
    auto u32 = [&](std::uint32_t n) {
        out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    };
    auto save = [&](auto values) {
        for (float v : values) {
            if (!std::isfinite(v)) throw std::runtime_error("non-finite reference");
        }
        if (values.size()) out.write(reinterpret_cast<const char*>(values.data()), values.size() * 4);
    };
    out.write("DVR1", 4);
    u32(data.getLODCount());
    u32(data.getRawControlCount());
    u32(data.getGUIControlCount());
    u32(9u * data.getJointCount());
    u32(data.getBlendShapeChannelCount());
    u32(data.getAnimatedMapCount());
    u32(scalars.size() + rotations.size() * 6 + 128);
    u32(data.getGUIControlCount() ? data.getGUIControlCount() * 2 + 64 : 0);
    for (std::uint16_t lod = 0; lod < data.getLODCount(); ++lod) {
        Instance ins(rl4::RigInstance::create(rig.get()), &rl4::RigInstance::destroy);
        if (!ins) throw std::runtime_error("failed to construct instance");
        ins->setLOD(lod);
        auto raw = ins->getRawControlValues();
        auto gui = ins->getGUIControlValues();
        auto neutral = [&]() {
            std::fill(raw.begin(), raw.end(), 0.0f);
            for (unsigned i : rotations) raw[i + 3] = 1.0f;
        };
        auto emit = [&](bool use_gui = false) {
            if (use_gui) {
                save(gui);
                rig->mapGUIToRawControls(ins.get());
                // The UI does not set joint drivers. Supply the rest rotations.
                for (unsigned i : rotations) raw[i + 3] = 1.0f;
            } else {
                save(raw);
            }
            rig->calculate(ins.get());
            save(ins->getJointOutputs());
            save(ins->getBlendShapeOutputs());
            save(ins->getAnimatedMapOutputs());
        };
        std::uint32_t seed = 865143u;
        auto chance = [&]() {
            seed = seed * 1664525u + 1013904223u;
            return (seed >> 8) * (1.0f / 16777216.0f);
        };
        for (unsigned i : scalars) {
            neutral();
            raw[i] = 1;
            emit();
        }
        for (unsigned i : rotations) {
            for (unsigned axis = 0; axis < 3; ++axis) {
                for (float theta : {-0.18f, 0.18f}) {
                    neutral();
                    raw[i + axis] = std::sin(theta);
                    raw[i + 3] = std::cos(theta);
                    emit();
                }
            }
        }
        for (unsigned pose = 0; pose < 128; ++pose) {
            neutral();
            bool rest = pose == 0 || pose == 127;
            for (unsigned i : scalars) raw[i] = (rest || chance() > .11f) ? 0.f : chance() * .85f;
            for (unsigned i : rotations) {
                const float x = chance() - .5f, y = chance() - .5f, z = chance() - .5f;
                const float length = std::sqrt(x * x + y * y + z * z);
                const float theta = rest ? 0.f : (chance() - .5f) * (scalars.empty() ? 1.15f : .62f);
                const float s = std::sin(theta) / length;
                raw[i] = x * s;
                raw[i + 1] = y * s;
                raw[i + 2] = z * s;
                raw[i + 3] = std::cos(theta);
            }
            emit();
        }
        if (!gui.size()) continue;
        for (unsigned i = 0; i < gui.size(); ++i) {
            for (float v : {-1.f, 1.f}) {
                std::fill(gui.begin(), gui.end(), 0.f);
                gui[i] = v;
                emit(true);
            }
        }
        for (unsigned pose = 0; pose < 64; ++pose) {
            for (float& v : gui) v = (pose == 63 || chance() > .17f) ? 0.f : 2.f * chance() - 1.f;
            emit(true);
        }
    }
}

int main(int argc, char** argv) try {
    if (argc != 3 || std::filesystem::exists(argv[2])) {
        std::cerr << "Usage: rig-reference SOURCE.dna NEW-PRIVATE-FILE.dvr\n";
        return 2;
    }
    using File = std::unique_ptr<dna::FileStream, decltype(&dna::FileStream::destroy)>;
    using DNA = std::unique_ptr<dna::BinaryStreamReader, decltype(&dna::BinaryStreamReader::destroy)>;
    File stream(dna::FileStream::create(argv[1], trio::AccessMode::Read, trio::OpenMode::Binary),
                &dna::FileStream::destroy);
    if (!stream) return 1;
    DNA data(dna::BinaryStreamReader::create(stream.get(), dna::Configuration{}),
             &dna::BinaryStreamReader::destroy);
    if (!data) return 1;
    data->read();
    if (!dna::Status::isOk()) throw std::runtime_error(dna::Status::get().message);
    std::ofstream out(argv[2], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    sample(*data, out);
    out.close();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
