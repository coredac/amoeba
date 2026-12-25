//===- target-architecture-graph.cpp - TargetArchitecture graph core tests ===//
//
// Programmatic unit tests for TargetArchitecture's unified hardware graph,
// multi-CGRA routing/masking, heterogeneous domain/spatial budgets, streaming
// vs. DMA latency modeling, bank conflict efficiency, and PR #20 buffer/transfer
// compatibility.
//
//===----------------------------------------------------------------------===//

#include "Orbit/Architecture/TargetArchitecture.h"
#include "Orbit/Graph/DataflowGraph.h"
#include "TaskflowDialect/TaskflowDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace mlir::taskflow;

namespace {

int checks = 0;

void check(bool condition, const char *message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    std::exit(1);
  }
  ++checks;
}

void checkNear(double actual, double expected, double tolerance,
               const char *message) {
  if (!std::isfinite(actual) || !std::isfinite(expected) ||
      std::fabs(actual - expected) > tolerance) {
    std::cerr << "FAIL: " << message << " (actual=" << actual
              << ", expected=" << expected << ")\n";
    std::exit(1);
  }
  ++checks;
}

void expectError(bool succeeded, const std::string &error, const char *needle,
                 const char *label) {
  if (succeeded || error.find(needle) == std::string::npos) {
    std::cerr << "FAIL (" << label << "): expected error containing '" << needle
              << "', got succeeded=" << succeeded << " error='" << error
              << "'\n";
    std::exit(1);
  }
  ++checks;
}

// Builds a programmatic 4-CGRA fabric with cgra_2 disabled, shared banked SRAM
// attached via Compute <-> Memory edges, NoC Compute <-> Compute edges, and an
// off-chip DRAM backing the shared SRAM.
TargetArchitecture buildMultiCgraGraph() {
  TargetArchitecture arch("multi-cgra-2x2", /*clockFreqMHz=*/1000.0);
  arch.setArrayShape(2, 2);
  arch.addDomain(ResourceDomain{"chip", "", "device", {}});
  arch.addDomain(ResourceDomain{"fabric", "chip", "spatial_array", {}});

  for (int idx = 0; idx < 4; ++idx) {
    HardwareResource cgra;
    cgra.id = "cgra_" + std::to_string(idx);
    cgra.kind = "compute";
    cgra.capacity = 1;
    cgra.domain = "fabric";
    cgra.allocationMode = "spatial_temporal";
    cgra.enabled = (idx != 2); // Mask cgra_2 to verify Dijkstra bypasses it.
    cgra.reconfigLatencyMs = 0.05;
    arch.addResource(std::move(cgra));
  }

  HardwareMemory sharedSram("shared_sram", "sram", 1ULL << 20, 64);
  sharedSram.setDomain("fabric")
      .setNumBanks(16)
      .setBankWidthBytes(32)
      .setAccessCycles(2.0)
      .setBandwidth(32e6); // 32 GB/s in bytes/ms
  arch.addMemory(std::move(sharedSram));

  HardwareMemory dram("dram", "dram", 1ULL << 30, 64);
  dram.setDomain("chip")
      .setAccessCycles(40.0)
      .setBandwidth(16e6)
      .addAccessibleComputeUnit("cgra_0");
  arch.addMemory(std::move(dram));

  // Direct Compute <-> Memory edges attaching active CGRAs to shared_sram.
  for (int idx = 0; idx < 4; ++idx) {
    std::string cgraId = "cgra_" + std::to_string(idx);
    HardwareChannel toSram("edge_" + cgraId + "_to_sram", "sram_port", cgraId,
                           "shared_sram");
    toSram.setEndpointNodeKinds(GraphNodeKind::Compute, GraphNodeKind::Memory)
        .setTimeUnit(TimeUnit::Cycles)
        .setStartupLatency(2.0)
        .setBandwidth(32.0); // 32 B/cycle = 32 GB/s @ 1 GHz
    arch.addChannel(std::move(toSram));

    HardwareChannel fromSram("edge_sram_to_" + cgraId, "sram_port",
                             "shared_sram", cgraId);
    fromSram.setEndpointNodeKinds(GraphNodeKind::Memory, GraphNodeKind::Compute)
        .setTimeUnit(TimeUnit::Cycles)
        .setStartupLatency(2.0)
        .setBandwidth(32.0);
    arch.addChannel(std::move(fromSram));
  }

  HardwareResource dmaEngine;
  dmaEngine.id = "dma_engine";
  dmaEngine.kind = "communication";
  dmaEngine.capacity = 1;
  dmaEngine.domain = "chip";
  arch.addResource(std::move(dmaEngine));

  // Memory <-> Memory DMA edge between shared_sram and dram.
  HardwareChannel sramToDram("dma_sram_to_dram", "dma", "shared_sram", "dram");
  sramToDram.setEndpointNodeKinds(GraphNodeKind::Memory, GraphNodeKind::Memory)
      .setResource("dma_engine")
      .setTimeUnit(TimeUnit::Milliseconds)
      .setStartupLatency(0.01)
      .setBandwidth(16e6); // 16 GB/s = 16e6 B/ms
  arch.addChannel(std::move(sramToDram));

  // NoC Compute <-> Compute links:
  // Fast route goes 0 -> 2 -> 3 (blocked because cgra_2 is disabled).
  // Detour route goes 0 -> 1 -> 3 (active).
  auto addNoc = [&](std::string name, std::string src, std::string dst,
                    double startupMs, double bwBytesPerMs) {
    HardwareChannel noc(std::move(name), "noc", std::move(src), std::move(dst));
    noc.setEndpointNodeKinds(GraphNodeKind::Compute, GraphNodeKind::Compute)
        .setTimeUnit(TimeUnit::Milliseconds)
        .setStartupLatency(startupMs)
        .setBandwidth(bwBytesPerMs);
    arch.addChannel(std::move(noc));
  };
  addNoc("noc_0_to_2", "cgra_0", "cgra_2", 0.0000005, 128e6);
  addNoc("noc_2_to_3", "cgra_2", "cgra_3", 0.0000005, 128e6);
  addNoc("noc_0_to_1", "cgra_0", "cgra_1", 0.000001, 64e6);
  addNoc("noc_1_to_3", "cgra_1", "cgra_3", 0.000001, 64e6);

  return arch;
}

void testMultiCgraGraph() {
  TargetArchitecture arch = buildMultiCgraGraph();
  std::string error;
  check(arch.validate(error), "multi-CGRA hardware graph validates cleanly");

  // Direct memory accessibility via Compute <-> Memory edges and fallback.
  check(arch.isMemoryAccessible("shared_sram", "cgra_0"),
        "cgra_0 accesses shared_sram via Compute<->Memory edge");
  check(!arch.isMemoryAccessible("shared_sram", "cgra_2"),
        "disabled cgra_2 cannot access shared_sram");
  check(arch.isMemoryAccessible("dram", "cgra_0"),
        "cgra_0 accesses dram via accessibleComputeUnits");

  std::vector<MemoryAccessInfo> cgra0Mems = arch.getAccessibleMemories("cgra_0");
  check(cgra0Mems.size() == 2,
        "cgra_0 has 2 directly accessible memories (shared_sram + dram)");
  check(cgra0Mems[0].memoryName == "shared_sram",
        "first accessible memory comes from explicit Compute<->Memory edge");
  check(cgra0Mems[0].channelName == "edge_cgra_0_to_sram" ||
            cgra0Mems[0].channelName == "edge_sram_to_cgra_0",
        "edge channel name recorded on MemoryAccessInfo");
  check(cgra0Mems[0].accessLatencyCycles.has_value(),
        "edge access latency resolved in cycles");
  checkNear(*cgra0Mems[0].accessLatencyCycles, 2.0, 1e-6,
            "cgra_0 -> shared_sram access latency is 2 cycles");
  check(cgra0Mems[0].bandwidthBytesPerMs.has_value(),
        "edge bandwidth resolved in bytes/ms");
  checkNear(*cgra0Mems[0].bandwidthBytesPerMs, 32e6, 1e2,
            "32 B/cyc @ 1 GHz == 32e6 B/ms");

  // Disabled cgra_2 returns empty accessible memories.
  check(arch.getAccessibleMemories("cgra_2").empty(),
        "disabled cgra_2 reports zero accessible memories");

  // Dijkstra routing cgra_0 -> cgra_3 must bypass disabled cgra_2 via cgra_1.
  GraphPathResult nocPath;
  check(arch.findMinLatencyPath("cgra_0", "cgra_3", /*payloadBytes=*/4096,
                                nocPath, error),
        "findMinLatencyPath routes around disabled cgra_2");
  check(nocPath.channelIds.size() == 2 &&
            nocPath.channelIds[0] == "noc_0_to_1" &&
            nocPath.channelIds[1] == "noc_1_to_3",
        "Dijkstra selects detour cgra_0 -> cgra_1 -> cgra_3");
  const double expectedHopMs = 0.000001 + 4096.0 / 64e6;
  checkNear(nocPath.totalLatencyMs, 2.0 * expectedHopMs, 1e-9,
            "detour latency equals sum of 2 NoC hops");

  // Disabled destination must fail closed.
  GraphPathResult blockedPath;
  expectError(
      arch.findMinLatencyPath("cgra_0", "cgra_2", 1024, blockedPath, error),
      error, "disabled", "routing into disabled cgra_2");

  // Mixed Compute -> Memory -> Memory path: cgra_1 -> shared_sram -> dram.
  GraphPathResult mixedPath;
  check(arch.findMinLatencyPath("cgra_1", "dram", /*payloadBytes=*/16384,
                                mixedPath, error),
        "mixed Compute -> Memory -> Memory Dijkstra path succeeds");
  check(mixedPath.channelIds.size() == 2 &&
            mixedPath.channelIds[0] == "edge_cgra_1_to_sram" &&
            mixedPath.channelIds[1] == "dma_sram_to_dram",
        "mixed path traverses edge_cgra_1_to_sram then dma_sram_to_dram");
  const double edgeCyclesMs = (2.0 + 16384.0 / 32.0) / 1e6;
  const double dmaMs = 0.01 + 16384.0 / 16e6;
  checkNear(mixedPath.totalLatencyMs, edgeCyclesMs + dmaMs, 1e-9,
            "mixed path totalLatencyMs matches edge + DMA");
}

void testHeterogeneousDomainsBudgetsAndChannels() {
  TargetArchitecture arch("hetero-sda", /*clockFreqMHz=*/500.0);
  arch.setArrayShape(8, 4);

  // 3-level domain hierarchy: soc -> array -> tile_0_0, plus soc -> fabric.
  arch.addDomain(ResourceDomain{"soc", "", "device", {}});
  arch.addDomain(ResourceDomain{"array", "soc", "spatial_array", {}});
  arch.addDomain(
      ResourceDomain{"tile_0_0", "array", "tile", {{"col", 0}, {"row", 0}}});
  arch.addDomain(ResourceDomain{"fabric", "soc", "fabric", {}});

  // Shared spatial pools and compute resources with transitive sharedResources.
  HardwareResource streamPorts;
  streamPorts.id = "stream_ports";
  streamPorts.kind = "shared";
  streamPorts.capacity = 16;
  streamPorts.domain = "array";
  streamPorts.allocationMode = "spatial_temporal";
  arch.addResource(std::move(streamPorts));

  HardwareResource computeTiles;
  computeTiles.id = "compute_tile";
  computeTiles.kind = "compute";
  computeTiles.capacity = 8;
  computeTiles.domain = "tile_0_0";
  computeTiles.allocationMode = "spatial_temporal";
  computeTiles.sharedResources["stream_ports"] = 2; // 1 tile -> 2 stream_ports
  arch.addResource(std::move(computeTiles));

  HardwareResource fabricSlots;
  fabricSlots.id = "fabric_slots";
  fabricSlots.kind = "shared";
  fabricSlots.capacity = 4;
  fabricSlots.domain = "fabric";
  fabricSlots.allocationMode = "spatial_static";
  arch.addResource(std::move(fabricSlots));

  HardwareResource fabricEngine;
  fabricEngine.id = "fabric_engine";
  fabricEngine.kind = "compute";
  fabricEngine.capacity = 2;
  fabricEngine.domain = "fabric";
  fabricEngine.allocationMode = "spatial_static";
  fabricEngine.sharedResources["fabric_slots"] = 2;
  arch.addResource(std::move(fabricEngine));

  // Memories: dram -> l2 -> l1.
  HardwareMemory dram("dram", "dram", 1ULL << 30, 64);
  dram.setDomain("soc").addAccessibleComputeUnit("fabric_engine");
  arch.addMemory(std::move(dram));

  HardwareMemory l2("l2", "sram", 512ULL << 10, 64);
  l2.setDomain("array")
      .setNumBanks(16)
      .addAccessibleComputeUnit("fabric_engine")
      .addAccessibleComputeUnit("compute_tile");
  arch.addMemory(std::move(l2));

  HardwareMemory l1("l1", "sram", 64ULL << 10, 16);
  l1.setDomain("tile_0_0")
      .setNumBanks(8)
      .addAccessibleComputeUnit("compute_tile");
  arch.addMemory(std::move(l1));

  HardwareResource dmaTransfer;
  dmaTransfer.id = "dma_transfer";
  dmaTransfer.kind = "communication";
  dmaTransfer.capacity = 2;
  dmaTransfer.domain = "soc";
  arch.addResource(std::move(dmaTransfer));

  HardwareResource streamLink;
  streamLink.id = "stream_link";
  streamLink.kind = "communication";
  streamLink.capacity = 4;
  streamLink.domain = "array";
  arch.addResource(std::move(streamLink));

  // DMA channel dram -> l2 with dimensionality/stride/payload caps.
  HardwareChannel dmaChannel("dma_dram_to_l2", "dma", "dram", "l2");
  dmaChannel.setTransferMode(TransferMode::Dma)
      .setResource("dma_transfer")
      .setTimeUnit(TimeUnit::Milliseconds)
      .setStartupLatency(0.02)
      .setBandwidth(20e6) // 20 GB/s
      .setMinBytes(64)
      .setMaxBytes(1ULL << 20)
      .setMaxDims(4)
      .setMaxStrideBytes(65536);
  arch.addChannel(std::move(dmaChannel));

  // Streaming channel l2 -> l1 with initiation interval.
  HardwareChannel streamChannel("stream_l2_to_l1", "stream", "l2", "l1");
  streamChannel.setTransferMode(TransferMode::Streaming)
      .setResource("stream_link")
      .setTimeUnit(TimeUnit::Milliseconds)
      .setStartupLatency(0.002)
      .setBandwidth(40e6) // 40 GB/s
      .setInitiationIntervalMs(0.001)
      .setFifoDepthBytes(4096)
      .setCommunicationMode(CommunicationMode::Broadcast)
      .setMaxFanout(4);
  arch.addChannel(std::move(streamChannel));

  std::string error;
  check(arch.validate(error), "heterogeneous accelerator graph validates");

  // Domain containment and ownership queries.
  check(arch.domainContains("soc", "tile_0_0"),
        "soc transitively contains tile_0_0");
  check(arch.domainContains("array", "array"), "domainContains is reflexive");
  check(!arch.domainContains("fabric", "tile_0_0"),
        "fabric does not contain tile_0_0");
  auto owner = arch.resourceOwner("compute_tile");
  check(owner.has_value() && *owner == "tile_0_0",
        "resourceOwner resolves compute_tile -> tile_0_0");
  check(!arch.resourceOwner("missing_res").has_value(),
        "resourceOwner returns nullopt for missing resource");

  // Static spatial budget with transitive sharedResources closure.
  std::map<std::string, uint64_t> usedStatic;
  std::vector<std::map<std::string, uint64_t>> okStatic = {
      {{"fabric_engine", 1}}, {{"fabric_engine", 1}}};
  check(arch.checkStaticSpatialBudget(okStatic, usedStatic, error),
        "2 fabric_engines fit within 4 fabric_slots");
  check(usedStatic["fabric_engine"] == 2 && usedStatic["fabric_slots"] == 4,
        "static budget records transitive fabric_slots=4");

  std::vector<std::map<std::string, uint64_t>> overStatic = {
      {{"fabric_engine", 2}}, {{"fabric_slots", 1}}};
  expectError(arch.checkStaticSpatialBudget(overStatic, usedStatic, error),
              error, "budget exceeded", "static spatial overflow");

  // Spatial-temporal budget with transitive sharedResources closure.
  std::map<std::string, uint64_t> usedSpatialTemporal;
  std::vector<std::vector<std::map<std::string, uint64_t>>> okSlices = {
      {{{"compute_tile", 4}}, {{"compute_tile", 4}}}, // slice 0: 8 tiles, 16 ports
      {{{"compute_tile", 3}}}                         // slice 1: 3 tiles, 6 ports
  };
  check(arch.checkSpatialTemporalBudget(okSlices, usedSpatialTemporal, error),
        "spatial_temporal budget passes at exact 16 stream_ports");
  check(usedSpatialTemporal["compute_tile"] == 8 &&
            usedSpatialTemporal["stream_ports"] == 16,
        "spatial_temporal peak records compute_tile=8 and stream_ports=16");

  std::vector<std::vector<std::map<std::string, uint64_t>>> overSlices = {
      {{{"compute_tile", 8}}, {{"stream_ports", 1}}} // 17 > 16 ports
  };
  expectError(
      arch.checkSpatialTemporalBudget(overSlices, usedSpatialTemporal, error),
      error, "budget exceeded",
      "spatial_temporal transitive stream_ports overflow");

  // Streaming vs DMA estimateTransferMs.
  const HardwareChannel *dmaPtr = arch.findChannel("dma_dram_to_l2");
  const HardwareChannel *streamPtr = arch.findChannel("stream_l2_to_l1");
  check(dmaPtr != nullptr && streamPtr != nullptr, "channels found by name");

  double startupMs = 0.0;
  double bodyMs = 0.0;
  auto dmaTotal = dmaPtr->estimateTransferMs(/*bytes=*/20000, &startupMs,
                                             &bodyMs, /*streamTiles=*/16);
  check(dmaTotal.has_value(), "DMA transfer latency computed");
  checkNear(startupMs, 0.02, 1e-9, "DMA startup latency");
  checkNear(bodyMs, 20000.0 / 20e6, 1e-9, "DMA body latency ignores tiles");
  checkNear(*dmaTotal, 0.02 + 0.001, 1e-9, "DMA total latency");

  // Streaming with 16 tiles: (16 - 1) * 0.001 = 0.015 ms > 20000 / 40e6 (0.0005).
  auto streamTotal = streamPtr->estimateTransferMs(/*bytes=*/20000, &startupMs,
                                                   &bodyMs, /*streamTiles=*/16);
  check(streamTotal.has_value(), "Streaming transfer latency computed");
  checkNear(startupMs, 0.002, 1e-9, "Streaming startup latency");
  checkNear(bodyMs, 0.015, 1e-9,
            "Streaming body dominated by (streamTiles - 1) * II");
  checkNear(*streamTotal, 0.017, 1e-9, "Streaming total latency");

  // DMA capability bounds check.
  check(dmaPtr->checkDmaCapability(/*dims=*/3, /*maxStrideBytes=*/4096,
                                   /*payloadBytes=*/8192, error),
        "legal 3D DMA transfer passes capability check");
  expectError(dmaPtr->checkDmaCapability(5, 4096, 8192, error), error,
              "max_dims", "DMA dims > maxDims");
  expectError(dmaPtr->checkDmaCapability(2, 131072, 8192, error), error,
              "max_stride_bytes", "DMA stride > maxStrideBytes");
  expectError(dmaPtr->checkDmaCapability(2, 1024, 32, error), error,
              "payload out of bounds", "DMA payload < minBytes");

  // Bank conflict efficiency: independently hand-derived exact values.
  // B=2, K=2: 4 equiprobable pairs {(0,0)->1, (0,1)->2, (1,0)->2, (1,1)->1};
  //   E[distinct] = 6/4 = 1.5, efficiency = 1.5 / 2 = 0.75.
  // B=4, K=2: 16 equiprobable pairs (4 collisions->1, 12 distinct->2);
  //   E[distinct] = 28/16 = 1.75, efficiency = 1.75 / 2 = 0.875.
  // B=1, K=4: all 4 accesses hit the single bank -> efficiency = 1/4 = 0.25.
  checkNear(TargetArchitecture::computeBankConflictEfficiency(0, 4), 1.0, 1e-12,
            "zero banks returns 1.0");
  checkNear(TargetArchitecture::computeBankConflictEfficiency(8, 0), 1.0, 1e-12,
            "zero accesses returns 1.0");
  checkNear(TargetArchitecture::computeBankConflictEfficiency(8, 1), 1.0, 1e-12,
            "single access has 1.0 bank efficiency");
  checkNear(TargetArchitecture::computeBankConflictEfficiency(2, 2), 0.75,
            1e-12, "B=2, K=2 exact efficiency is 0.75");
  checkNear(TargetArchitecture::computeBankConflictEfficiency(4, 2), 0.875,
            1e-12, "B=4, K=2 exact efficiency is 0.875");
  checkNear(TargetArchitecture::computeBankConflictEfficiency(1, 4), 0.25,
            1e-12, "B=1, K=4 exact efficiency is 0.25");

  // Multi-hop memory path BFS: dram -> l2 -> l1.
  std::vector<std::string> memPath;
  check(arch.findMemoryPath("dram", "l1", memPath, error),
        "findMemoryPath discovers dram -> l2 -> l1");
  check(memPath.size() == 2 && memPath[0] == "dma_dram_to_l2" &&
            memPath[1] == "stream_l2_to_l1",
        "findMemoryPath returns exact 2-hop channel sequence");
}

TargetArchitecture buildMinimalValidArch() {
  TargetArchitecture arch("minimal", /*clockFreqMHz=*/1000.0);
  arch.addDomain(ResourceDomain{"soc", "", "device", {}});
  HardwareResource compute;
  compute.id = "pe0";
  compute.kind = "compute";
  compute.capacity = 4;
  compute.domain = "soc";
  compute.allocationMode = "spatial_temporal";
  arch.addResource(compute);

  HardwareResource comm;
  comm.id = "dma0";
  comm.kind = "communication";
  comm.capacity = 1;
  comm.domain = "soc";
  arch.addResource(comm);

  HardwareMemory dram("dram", "dram", 1ULL << 20, 64);
  dram.setDomain("soc").addAccessibleComputeUnit("pe0");
  arch.addMemory(dram);
  return arch;
}

void testValidationContracts() {
  std::string error;
  TargetArchitecture validBase = buildMinimalValidArch();
  check(validBase.validate(error), "minimal valid architecture passes");

  // Invalid global parameters.
  {
    TargetArchitecture arch = buildMinimalValidArch();
    arch.setClockFreqMHz(0.0);
    expectError(arch.validate(error), error, "clock_freq_mhz must be finite",
                "zero clock");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    arch.setClockFreqMHz(std::numeric_limits<double>::quiet_NaN());
    expectError(arch.validate(error), error, "clock_freq_mhz must be finite",
                "NaN clock");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    arch.setArrayShape(0, 2);
    expectError(arch.validate(error), error, "array dimensions must be > 0",
                "zero arrayCols");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    arch.setArrayShape(2, 0);
    expectError(arch.validate(error), error, "array dimensions must be > 0",
                "zero arrayRows");
  }

  // Domain validation: empty axis, empty id/kind, duplicate, missing parent, cycle.
  {
    TargetArchitecture arch = buildMinimalValidArch();
    arch.addDomain(ResourceDomain{"tile", "soc", "tile", {{"", 0}}});
    expectError(arch.validate(error), error, "empty domain coordinate axis",
                "empty coordinate axis");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    arch.addDomain(ResourceDomain{"", "soc", "tile", {}});
    expectError(arch.validate(error), error, "invalid or duplicate domain",
                "empty domain id");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    arch.addDomain(ResourceDomain{"soc", "", "device", {}});
    expectError(arch.validate(error), error, "invalid or duplicate domain",
                "duplicate domain");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    arch.addDomain(ResourceDomain{"orphan", "missing_parent", "tile", {}});
    expectError(arch.validate(error), error, "unknown parent or cyclic domain",
                "missing parent domain");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    arch.addDomain(ResourceDomain{"dom_a", "dom_b", "tile", {}});
    arch.addDomain(ResourceDomain{"dom_b", "dom_a", "tile", {}});
    expectError(arch.validate(error), error, "unknown parent or cyclic domain",
                "domain cycle");
  }

  // Resource validation: duplicate, zero capacity, bad/legacy kinds & modes,
  // unknown owner, invalid reconfig latency, and unknown/zero/over-capacity/
  // cyclic shared_resources.
  auto checkBadResource = [&](const HardwareResource &badResource,
                              const char *needle, const char *label) {
    TargetArchitecture arch = buildMinimalValidArch();
    arch.addResource(badResource);
    expectError(arch.validate(error), error, needle, label);
  };
  {
    HardwareResource duplicate;
    duplicate.id = "pe0";
    duplicate.kind = "compute";
    duplicate.capacity = 1;
    checkBadResource(duplicate, "invalid resource 'pe0'", "duplicate resource");
  }
  {
    HardwareResource zeroCap;
    zeroCap.id = "pe_zero";
    zeroCap.kind = "compute";
    zeroCap.capacity = 0;
    checkBadResource(zeroCap, "invalid resource 'pe_zero'", "zero capacity");
  }
  {
    HardwareResource badKind;
    badKind.id = "r_badkind";
    badKind.kind = "invalid_kind";
    badKind.capacity = 1;
    checkBadResource(badKind, "invalid resource 'r_badkind'", "invalid kind");
  }
  {
    HardwareResource legacyTransfer;
    legacyTransfer.id = "r_legacy_transfer";
    legacyTransfer.kind = "transfer";
    legacyTransfer.capacity = 1;
    checkBadResource(legacyTransfer, "invalid resource 'r_legacy_transfer'",
                     "legacy transfer kind rejected");
  }
  {
    HardwareResource legacySubmission;
    legacySubmission.id = "r_legacy_sub";
    legacySubmission.kind = "submission";
    legacySubmission.capacity = 1;
    checkBadResource(legacySubmission, "invalid resource 'r_legacy_sub'",
                     "legacy submission kind rejected");
  }
  {
    HardwareResource badMode;
    badMode.id = "r_badmode";
    badMode.kind = "shared";
    badMode.capacity = 1;
    badMode.allocationMode = "dynamic";
    checkBadResource(badMode, "invalid resource 'r_badmode'", "invalid mode");
  }
  {
    HardwareResource legacyMode;
    legacyMode.id = "r_legacy_mode";
    legacyMode.kind = "shared";
    legacyMode.capacity = 1;
    legacyMode.allocationMode = "spatial_per_slice";
    checkBadResource(legacyMode, "invalid resource 'r_legacy_mode'",
                     "legacy spatial_per_slice mode rejected");
  }
  {
    HardwareResource badOwner;
    badOwner.id = "r_badowner";
    badOwner.kind = "shared";
    badOwner.capacity = 1;
    badOwner.domain = "nonexistent";
    checkBadResource(badOwner, "invalid resource 'r_badowner'", "unknown owner");
  }
  {
    HardwareResource badReconfig;
    badReconfig.id = "r_badreconfig";
    badReconfig.kind = "shared";
    badReconfig.capacity = 1;
    badReconfig.reconfigLatencyMs = -0.1;
    checkBadResource(badReconfig, "invalid resource 'r_badreconfig'",
                     "negative reconfigLatencyMs");
  }
  check(!tracksSpatialCapacity("temporal") &&
            tracksSpatialCapacity("spatial_temporal") &&
            tracksSpatialCapacity("spatial_static") &&
            !tracksSpatialCapacity("spatial_per_slice"),
        "tracksSpatialCapacity matches orthogonal allocation modes");
  {
    HardwareResource unknownShare;
    unknownShare.id = "r_share_missing";
    unknownShare.kind = "shared";
    unknownShare.capacity = 2;
    unknownShare.sharedResources["no_such_res"] = 1;
    checkBadResource(unknownShare, "invalid or cyclic shared_resources",
                     "unknown shared resource");
  }
  {
    HardwareResource zeroShare;
    zeroShare.id = "r_share_zero";
    zeroShare.kind = "shared";
    zeroShare.capacity = 2;
    zeroShare.sharedResources["pe0"] = 0;
    checkBadResource(zeroShare, "invalid or cyclic shared_resources",
                     "zero shared multiplier");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareResource cycleA;
    cycleA.id = "cyc_a";
    cycleA.kind = "shared";
    cycleA.capacity = 4;
    cycleA.sharedResources["cyc_b"] = 1;
    HardwareResource cycleB;
    cycleB.id = "cyc_b";
    cycleB.kind = "shared";
    cycleB.capacity = 4;
    cycleB.sharedResources["cyc_a"] = 1;
    arch.addResource(cycleA);
    arch.addResource(cycleB);
    expectError(arch.validate(error), error,
                "invalid or cyclic shared_resources", "cyclic shared_resources");
  }

  // Memory validation: empty memories, zero alignment/capacity, negative fields,
  // malformed accessors, unknown/duplicate accessor, inaccessible memory.
  {
    TargetArchitecture emptyArch("no-mems");
    expectError(emptyArch.validate(error), error,
                "at least one memory is required", "no memories");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareMemory badAlign("sram_align", "sram", 1024, 0);
    badAlign.addAccessibleComputeUnit("pe0");
    arch.addMemory(badAlign);
    expectError(arch.validate(error), error, "invalid or duplicate memory",
                "zero alignment");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareMemory zeroCap("sram_cap", "sram", 0, 16);
    zeroCap.addAccessibleComputeUnit("pe0");
    arch.addMemory(zeroCap);
    expectError(arch.validate(error), error, "invalid or duplicate memory",
                "zero capacity");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareMemory badBw("sram_bw", "sram", 1024, 16);
    badBw.setBandwidth(-1.0).addAccessibleComputeUnit("pe0");
    arch.addMemory(badBw);
    expectError(arch.validate(error), error, "invalid numeric parameter",
                "negative memory bandwidth");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareMemory badAccessorLat("sram_acclat", "sram", 1024, 16);
    badAccessorLat.setComputeUnitAccessCycles("pe0", -2.0)
        .addAccessibleComputeUnit("pe0");
    arch.addMemory(badAccessorLat);
    expectError(arch.validate(error), error,
                "invalid accessor_latency_cycles", "negative accessor latency");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareMemory unknownAcc("sram_unkacc", "sram", 1024, 16);
    unknownAcc.addAccessibleComputeUnit("dma0"); // transfer, not compute
    arch.addMemory(unknownAcc);
    expectError(arch.validate(error), error,
                "unknown or duplicate compute accessor", "non-compute accessor");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareMemory dupAcc("sram_dupacc", "sram", 1024, 16);
    dupAcc.addAccessibleComputeUnit("pe0").addAccessibleComputeUnit("pe0");
    arch.addMemory(dupAcc);
    expectError(arch.validate(error), error,
                "unknown or duplicate compute accessor", "duplicate accessor");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareMemory isolated("sram_iso", "sram", 1024, 16);
    arch.addMemory(isolated);
    expectError(arch.validate(error), error,
                "requires accessible_resources or a direct compute<->memory",
                "inaccessible memory");
  }

  // Channel validation: endpoints, forbidden vs permitted self-loops, channel
  // resource, numeric ranges, static demands.
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareChannel badEndpoint("ch_bad_src", "dma", "missing_mem", "dram");
    badEndpoint.setResource("dma0");
    arch.addChannel(badEndpoint);
    expectError(arch.validate(error), error, "invalid channel source endpoint",
                "unknown source memory");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareChannel badSelf("ch_dma_self", "dma", "dram", "dram");
    badSelf.setResource("dma0");
    arch.addChannel(badSelf);
    expectError(arch.validate(error), error,
                "self-loop channel requires streaming/cascade",
                "DMA self-loop rejected");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareChannel streamSelf("ch_stream_self", "stream", "dram", "dram");
    streamSelf.setResource("dma0").setTransferMode(TransferMode::Streaming);
    arch.addChannel(streamSelf);
    check(arch.validate(error), "streaming self-loop accepted");

    HardwareChannel cascadeSelf("ch_cascade_self", "cascade", "pe0", "pe0");
    cascadeSelf.setEndpointNodeKinds(GraphNodeKind::Compute,
                                     GraphNodeKind::Compute)
        .setCommunicationMode(CommunicationMode::Cascade);
    arch.addChannel(cascadeSelf);
    check(arch.validate(error), "cascade compute self-loop accepted");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareMemory sram("sram", "sram", 1024, 16);
    sram.addAccessibleComputeUnit("pe0");
    arch.addMemory(sram);
    HardwareChannel wrongRes("ch_wrong_res", "dma", "dram", "sram");
    wrongRes.setResource("pe0");
    arch.addChannel(wrongRes);
    expectError(arch.validate(error), error, "invalid channel resource",
                "compute resource on memory channel");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareChannel badBounds("ch_bounds", "stream", "pe0", "pe0");
    badBounds.setEndpointNodeKinds(GraphNodeKind::Compute,
                                   GraphNodeKind::Compute)
        .setTransferMode(TransferMode::Streaming)
        .setMinBytes(128)
        .setMaxBytes(64);
    arch.addChannel(badBounds);
    expectError(arch.validate(error), error, "invalid parameter on channel",
                "maxBytes < minBytes");
  }
  {
    TargetArchitecture arch = buildMinimalValidArch();
    HardwareChannel badDemand("ch_demand", "stream", "pe0", "pe0");
    badDemand
        .setEndpointNodeKinds(GraphNodeKind::Compute, GraphNodeKind::Compute)
        .setTransferMode(TransferMode::Streaming)
        .setStaticResourceDemands({{"dma0", 2}}); // temporal capacity is 1
    arch.addChannel(badDemand);
    expectError(arch.validate(error), error, "invalid static_resource_demands",
                "temporal static demand over capacity");
  }
}

void testRoutingCollisionOverflowAndEdgeCases() {
  std::string error;

  // 1. Memory/compute ID collision: memory "node_x" + disabled compute "node_x".
  {
    TargetArchitecture arch("collision-graph", /*clockFreqMHz=*/1000.0);
    HardwareResource activeCompute;
    activeCompute.id = "pe_src";
    activeCompute.kind = "compute";
    activeCompute.capacity = 1;
    arch.addResource(activeCompute);

    HardwareResource disabledCollision;
    disabledCollision.id = "node_x";
    disabledCollision.kind = "compute";
    disabledCollision.capacity = 1;
    disabledCollision.enabled = false;
    arch.addResource(disabledCollision);

    HardwareResource dstCompute;
    dstCompute.id = "pe_dst";
    dstCompute.kind = "compute";
    dstCompute.capacity = 1;
    arch.addResource(dstCompute);

    HardwareMemory memCollision("node_x", "sram", 4096, 64);
    memCollision.addAccessibleComputeUnit("pe_src");
    arch.addMemory(memCollision);

    HardwareMemory memDst("mem_dst", "sram", 4096, 64);
    memDst.addAccessibleComputeUnit("pe_dst");
    arch.addMemory(memDst);

    HardwareResource dma;
    dma.id = "dma";
    dma.kind = "communication";
    dma.capacity = 1;
    arch.addResource(dma);

    // Compute path pe_src -> (Compute)node_x -> pe_dst must NOT be usable.
    HardwareChannel toDisabled("c_to_disabled", "noc", "pe_src", "node_x");
    toDisabled
        .setEndpointNodeKinds(GraphNodeKind::Compute, GraphNodeKind::Compute)
        .setTimeUnit(TimeUnit::Milliseconds)
        .setBandwidth(100e6);
    arch.addChannel(toDisabled);

    HardwareChannel fromDisabled("c_from_disabled", "noc", "node_x", "pe_dst");
    fromDisabled
        .setEndpointNodeKinds(GraphNodeKind::Compute, GraphNodeKind::Compute)
        .setTimeUnit(TimeUnit::Milliseconds)
        .setBandwidth(100e6);
    arch.addChannel(fromDisabled);

    // Memory path (Memory)node_x -> (Memory)mem_dst IS active.
    HardwareChannel memHop("m_x_to_dst", "dma", "node_x", "mem_dst");
    memHop.setResource("dma")
        .setTimeUnit(TimeUnit::Milliseconds)
        .setStartupLatency(0.01)
        .setBandwidth(10e6);
    arch.addChannel(memHop);

    check(arch.validate(error), "colliding memory/compute IDs validate");

    // Disabled compute "node_x" cannot be traversed from pe_src to pe_dst even
    // though memory "node_x" exists.
    GraphPathResult path;
    expectError(arch.findMinLatencyPath("pe_src", "pe_dst", 1024, path, error),
                error, "no calibrated active graph path",
                "disabled compute not bypassed by same-named memory");

    // Untyped lookup on colliding ID fails closed as ambiguous.
    expectError(arch.findMinLatencyPath("node_x", "mem_dst", 1024, path, error),
                error, "ambiguous graph path endpoint",
                "untyped colliding endpoint rejected");

    // Typed Memory lookup succeeds along Memory->Memory edge, and cannot jump
    // onto Compute->Compute edge to pe_dst.
    check(arch.findMinLatencyPath(GraphNodeKind::Memory, "node_x",
                                  GraphNodeKind::Memory, "mem_dst", 1000, path,
                                  error),
          "typed Memory routing from colliding node_x succeeds");
    check(path.sourceNodeKind == GraphNodeKind::Memory &&
              path.targetNodeKind == GraphNodeKind::Memory &&
              path.channelIds.size() == 1 && path.channelIds[0] == "m_x_to_dst",
          "typed Memory path returns exact channel and endpoint kinds");
    expectError(arch.findMinLatencyPath(GraphNodeKind::Memory, "node_x",
                                        GraphNodeKind::Compute, "pe_dst", 1000,
                                        path, error),
                error, "no calibrated active graph path",
                "Memory node_x cannot traverse Compute edge from node_x");
    expectError(arch.findMinLatencyPath(GraphNodeKind::Compute, "node_x",
                                        GraphNodeKind::Compute, "pe_dst", 1000,
                                        path, error),
                error, "unknown or disabled graph path endpoint",
                "typed disabled Compute node_x rejected");
  }

  // 2. Overflowing finite edge sums must not produce Inf success; finite
  //    alternative must be selected when present.
  {
    TargetArchitecture arch("overflow-graph", /*clockFreqMHz=*/1000.0);
    HardwareResource compute;
    compute.id = "pe0";
    compute.kind = "compute";
    compute.capacity = 1;
    arch.addResource(compute);
    HardwareResource dma;
    dma.id = "dma";
    dma.kind = "communication";
    dma.capacity = 1;
    arch.addResource(dma);

    for (const char *memName : {"m0", "m1", "m2"}) {
      HardwareMemory mem(memName, "sram", 4096, 64);
      mem.addAccessibleComputeUnit("pe0");
      arch.addMemory(mem);
    }

    const double hugeStartup = 1e308;
    HardwareChannel hop1("huge_1", "dma", "m0", "m1");
    hop1.setResource("dma")
        .setTimeUnit(TimeUnit::Milliseconds)
        .setStartupLatency(hugeStartup)
        .setBandwidth(1e9);
    HardwareChannel hop2("huge_2", "dma", "m1", "m2");
    hop2.setResource("dma")
        .setTimeUnit(TimeUnit::Milliseconds)
        .setStartupLatency(hugeStartup)
        .setBandwidth(1e9);
    arch.addChannel(hop1);
    arch.addChannel(hop2);

    GraphPathResult path;
    expectError(arch.findMinLatencyPath("m0", "m2", 64, path, error), error,
                "no calibrated active graph path",
                "overflowing 2-hop sum rejected instead of returning Inf");

    // Add a finite direct alternative and verify it is selected.
    HardwareChannel finiteAlt("finite_direct", "dma", "m0", "m2");
    finiteAlt.setResource("dma")
        .setTimeUnit(TimeUnit::Milliseconds)
        .setStartupLatency(1e100)
        .setBandwidth(1e9);
    arch.addChannel(finiteAlt);

    check(arch.findMinLatencyPath("m0", "m2", 64, path, error),
          "finite alternative selected over overflowing route");
    check(path.channelIds.size() == 1 && path.channelIds[0] == "finite_direct" &&
              std::isfinite(path.totalLatencyMs),
          "finite route exact channel and finite latency");
  }

  // 3. Competing routes: payload filtering, uncalibrated edge skip, relaxation
  //    of initially pricier path, tile-dependent streaming selection, same-node
  //    output reset, and memory BFS edge cases.
  {
    TargetArchitecture arch("routing-edges", /*clockFreqMHz=*/1000.0);
    HardwareResource compute;
    compute.id = "pe0";
    compute.kind = "compute";
    compute.capacity = 1;
    arch.addResource(compute);
    HardwareResource dma;
    dma.id = "dma";
    dma.kind = "communication";
    dma.capacity = 1;
    arch.addResource(dma);

    for (const char *memName : {"src", "mid", "dst"}) {
      HardwareMemory mem(memName, "sram", 65536, 64);
      mem.addAccessibleComputeUnit("pe0");
      arch.addMemory(mem);
    }

    // Uncalibrated direct channel (should be skipped).
    HardwareChannel uncal("uncal_direct", "dma", "src", "dst");
    uncal.setResource("dma").setTimeUnit(TimeUnit::Milliseconds);
    arch.addChannel(uncal);

    // Payload-bounded fast direct channel: [64, 512] bytes.
    HardwareChannel bounded("bounded_direct", "dma", "src", "dst");
    bounded.setResource("dma")
        .setTimeUnit(TimeUnit::Milliseconds)
        .setMinBytes(64)
        .setMaxBytes(512)
        .setStartupLatency(0.001)
        .setBandwidth(100e6);
    arch.addChannel(bounded);

    // Slow direct DMA channel: startup 0.10 ms.
    HardwareChannel slowDirect("slow_direct", "dma", "src", "dst");
    slowDirect.setResource("dma")
        .setTimeUnit(TimeUnit::Milliseconds)
        .setStartupLatency(0.10)
        .setBandwidth(10e6);
    arch.addChannel(slowDirect);

    // Fast 2-hop streaming route src -> mid -> dst (2 hops beat 1 slow hop for
    // small streamTiles, but loses for large streamTiles due to II).
    HardwareChannel fastHop1("fast_1", "stream", "src", "mid");
    fastHop1.setResource("dma")
        .setTransferMode(TransferMode::Streaming)
        .setTimeUnit(TimeUnit::Milliseconds)
        .setStartupLatency(0.01)
        .setBandwidth(100e6)
        .setInitiationIntervalMs(0.01);
    HardwareChannel fastHop2("fast_2", "stream", "mid", "dst");
    fastHop2.setResource("dma")
        .setTransferMode(TransferMode::Streaming)
        .setTimeUnit(TimeUnit::Milliseconds)
        .setStartupLatency(0.01)
        .setBandwidth(100e6)
        .setInitiationIntervalMs(0.01);
    arch.addChannel(fastHop1);
    arch.addChannel(fastHop2);

    GraphPathResult path;
    // Exact payload boundary 512 selects bounded_direct.
    check(arch.findMinLatencyPath("src", "dst", 512, path, error),
          "payload at maxBytes uses bounded_direct");
    check(path.channelIds.size() == 1 &&
              path.channelIds[0] == "bounded_direct",
          "bounded_direct chosen at 512 B");

    // Payload 1024 skips bounded_direct (>512) and uncal_direct; for 1 tile,
    // 2-hop streaming (0.02 + 2*(1024/1e8)) beats slow_direct (0.10 + 1024/1e7).
    check(arch.findMinLatencyPath("src", "dst", 1024, path, error,
                                  /*streamTiles=*/1),
          "2-hop streaming beats slow direct at streamTiles=1");
    check(path.channelIds.size() == 2 && path.channelIds[0] == "fast_1" &&
              path.channelIds[1] == "fast_2",
          "exact 2-hop streaming channels selected");
    checkNear(path.totalLatencyMs, 2.0 * (0.01 + 1024.0 / 100e6), 1e-12,
              "exact 2-hop streaming latency");

    // For 50 tiles, 2-hop streaming costs 2*(0.01 + 49*0.01) = 1.0 ms > slow_direct.
    check(arch.findMinLatencyPath("src", "dst", 1024, path, error,
                                  /*streamTiles=*/50),
          "slow_direct wins over streaming at streamTiles=50");
    check(path.channelIds.size() == 1 && path.channelIds[0] == "slow_direct",
          "slow_direct chosen at streamTiles=50");
    checkNear(path.totalLatencyMs, 0.10 + 1024.0 / 10e6, 1e-12,
              "exact slow_direct latency");

    // Same-node route clears previously populated result.
    check(arch.findMinLatencyPath("src", "src", 1024, path, error),
          "same-node route succeeds");
    check(path.channelIds.empty() && path.totalLatencyMs == 0.0,
          "same-node route resets channelIds and totalLatencyMs");

    // Reverse direction is unreachable.
    expectError(arch.findMinLatencyPath("dst", "src", 1024, path, error), error,
                "no calibrated active graph path", "directed reverse unreachable");

    // Memory BFS edge cases: same-memory, unknown endpoint, reverse unreachable,
    // 1-hop beats 2-hop.
    std::vector<std::string> memLinks;
    check(arch.findMemoryPath("src", "src", memLinks, error) &&
              memLinks.empty(),
          "findMemoryPath same-memory returns empty path");
    expectError(arch.findMemoryPath("src", "unknown_mem", memLinks, error),
                error, "unknown path endpoint", "findMemoryPath unknown target");
    expectError(arch.findMemoryPath("dst", "src", memLinks, error), error,
                "no transfer path", "findMemoryPath reverse unreachable");
    check(arch.findMemoryPath("src", "dst", memLinks, error) &&
              memLinks.size() == 1,
          "findMemoryPath picks 1-hop over 2-hop");
  }

  // 4. Spatial budget closure (2-link chain, converging max, overflow,
  //    convenience overloads), estimateTransferMs edge cases, DMA boundaries,
  //    memory accessibility precedence & fallbacks, and API lookup misses.
  {
    TargetArchitecture arch("spatial-and-misc", /*clockFreqMHz=*/1000.0);
    arch.addDomain(ResourceDomain{"root", "", "device", {}});

    HardwareResource leaf;
    leaf.id = "leaf";
    leaf.kind = "shared";
    leaf.capacity = 20;
    leaf.allocationMode = "spatial_static";
    arch.addResource(leaf);

    HardwareResource mid;
    mid.id = "mid";
    mid.kind = "shared";
    mid.capacity = 10;
    mid.allocationMode = "spatial_static";
    mid.sharedResources["leaf"] = 2; // 1 mid -> 2 leaf
    arch.addResource(mid);

    HardwareResource top;
    top.id = "top";
    top.kind = "compute";
    top.capacity = 4;
    top.allocationMode = "spatial_static";
    top.sharedResources["mid"] = 2;  // 1 top -> 2 mid -> 4 leaf
    top.sharedResources["leaf"] = 3; // converging: max(3, 4) = 4 leaf!
    arch.addResource(top);

    HardwareResource temporalRes;
    temporalRes.id = "temp";
    temporalRes.kind = "communication";
    temporalRes.capacity = 2;
    temporalRes.allocationMode = "temporal";
    arch.addResource(temporalRes);

    HardwareMemory memA("mem_a", "sram", 4096, 64);
    memA.setAccessCycles(5.0)
        .setComputeUnitAccessCycles("top", 3.0)
        .setBandwidth(12e6)
        .addAccessibleComputeUnit("top");
    arch.addMemory(memA);

    // Reverse-only Memory -> Compute edge without clock conversion (missing
    // clock on separate arch tested below) and explicit edge overriding metadata.
    HardwareChannel revEdge("rev_mem_a", "port", "mem_a", "top");
    revEdge.setEndpointNodeKinds(GraphNodeKind::Memory, GraphNodeKind::Compute)
        .setTimeUnit(TimeUnit::Cycles)
        .setStartupLatency(1.0)
        .setBandwidth(64.0);
    arch.addChannel(revEdge);

    // Duplicate edge to same memory should be suppressed in getAccessibleMemories.
    HardwareChannel dupEdge("dup_mem_a", "port", "top", "mem_a");
    dupEdge.setEndpointNodeKinds(GraphNodeKind::Compute, GraphNodeKind::Memory)
        .setTimeUnit(TimeUnit::Cycles)
        .setStartupLatency(9.0)
        .setBandwidth(16.0);
    arch.addChannel(dupEdge);

    check(arch.validate(error), "spatial-and-misc validates");

    // 2-link transitive + converging max check: 2 top -> 4 mid -> max(6, 8) = 8 leaf.
    std::map<std::string, uint64_t> usedStatic;
    std::vector<std::map<std::string, uint64_t>> active = {{{"top", 2}}};
    check(arch.checkStaticSpatialBudget(active, usedStatic, error),
          "2-link converging spatial closure passes");
    check(usedStatic["top"] == 2 && usedStatic["mid"] == 4 &&
              usedStatic["leaf"] == 8,
          "converging closure takes max(6,8)=8 leaf without double counting");

    // Temporal filtering & unknown/zero reservation errors on canonical overload.
    std::vector<std::map<std::string, uint64_t>> temporalOnly = {{{"temp", 2}}};
    check(arch.checkStaticSpatialBudget(temporalOnly, usedStatic, error) &&
              usedStatic.empty(),
          "temporal resource filtered in static spatial check");
    std::vector<std::map<std::string, uint64_t>> unknownRes = {
        {{"missing", 1}}};
    expectError(arch.checkStaticSpatialBudget(unknownRes, usedStatic, error),
                error, "invalid or over-capacity reservation",
                "unknown spatial res");
    std::vector<std::map<std::string, uint64_t>> zeroDemand = {{{"top", 0}}};
    expectError(arch.checkStaticSpatialBudget(zeroDemand, usedStatic, error),
                error, "invalid or over-capacity reservation",
                "zero spatial demand");

    // Empty slices succeed on canonical checkSpatialTemporalBudget.
    std::map<std::string, uint64_t> emptyPeak;
    std::vector<std::vector<std::map<std::string, uint64_t>>> emptySlices = {
        {{}}};
    check(arch.checkSpatialTemporalBudget(emptySlices, emptyPeak, error) &&
              emptyPeak.empty(),
          "empty spatial_temporal slice succeeds");

    // Accessibility precedence & duplicate suppression.
    check(arch.isMemoryAccessible("mem_a", "top"), "mem_a accessible to top");
    check(!arch.isMemoryAccessible("mem_a", "temp"),
          "non-compute cannot access memory");
    check(!arch.isMemoryAccessible("no_mem", "top"),
          "unknown memory not accessible");
    auto accessible = arch.getAccessibleMemories("top");
    check(accessible.size() == 1 && accessible[0].channelName == "rev_mem_a",
          "explicit reverse edge takes precedence and suppresses duplicate");
    checkNear(*accessible[0].accessLatencyCycles, 1.0, 1e-9,
              "explicit edge startup latency overrides memory cycles");

    // API misses and endpoint kind reset.
    check(arch.findDomain("missing") == nullptr &&
              arch.getDomain(999) == nullptr,
          "domain lookup miss and out-of-bounds return nullptr");
    check(arch.findResource("missing") == nullptr &&
              arch.getResource(999) == nullptr,
          "resource lookup miss and out-of-bounds return nullptr");
    check(!arch.resourceOwner("top").has_value(),
          "ownerless resource returns nullopt");

    HardwareChannel resetChan("reset_ch", "dma", "mem_a", "mem_a");
    resetChan.setEndpointNodeKinds(GraphNodeKind::Compute,
                                   GraphNodeKind::Memory);
    check(resetChan.isDirectMemoryAccessEdge(), "override makes direct edge");
    resetChan.setEndpointKind(ChannelEndpointKind::Memory);
    check(resetChan.getSourceNodeKind() == GraphNodeKind::Memory &&
              resetChan.getTargetNodeKind() == GraphNodeKind::Memory,
          "setEndpointKind resets per-endpoint overrides");

    // estimateTransferMs error paths and zero-payload / bandwidth-dominated cases.
    HardwareChannel estChan("est_ch", "stream", "mem_a", "mem_a");
    estChan.setTransferMode(TransferMode::Streaming)
        .setTimeUnit(TimeUnit::Milliseconds)
        .setStartupLatency(0.005);
    auto zeroPayload = estChan.estimateTransferMs(0, nullptr, nullptr, 1, &error);
    check(zeroPayload.has_value(), "zero payload succeeds without bandwidth");
    checkNear(*zeroPayload, 0.005, 1e-12, "zero payload returns startup only");

    check(!estChan.estimateTransferMs(64, nullptr, nullptr, 1, &error)
               .has_value(),
          "non-zero payload without bandwidth fails");
    expectError(false, error, "uncalibrated bandwidth",
                "estimateTransferMs uncalibrated bandwidth diagnostic");

    estChan.setBandwidth(10e6).setInitiationIntervalMs(0.001);
    check(!estChan.estimateTransferMs(64, nullptr, nullptr, 0, &error)
               .has_value(),
          "streamTiles==0 fails");
    expectError(false, error, "streamTiles must be >= 1",
                "estimateTransferMs zero streamTiles diagnostic");

    // Bandwidth-dominated streaming: bytes/bw = 100000/10e6 = 0.01 ms > (4-1)*0.001 = 0.003 ms.
    double bodyMs = 0.0;
    auto bwDom = estChan.estimateTransferMs(100000, nullptr, &bodyMs, 4, &error);
    check(bwDom.has_value(), "bandwidth-dominated streaming succeeds");
    checkNear(bodyMs, 0.01, 1e-12, "streaming body dominated by bandwidth");

    // Missing clock conversion for Cycles channel.
    HardwareChannel noClock("no_clock", "dma", "mem_a", "mem_a");
    noClock.setTimeUnit(TimeUnit::Cycles).setStartupLatency(2.0).setBandwidth(4.0);
    check(!noClock.estimateTransferMs(16, nullptr, nullptr, 1, &error)
               .has_value(),
          "cycles channel without clock fails conversion");
    expectError(false, error, "cannot convert startupLatency to ms",
                "missing clock conversion diagnostic");

    // DMA capability exact boundaries and maxBytes rejection.
    HardwareChannel capChan("cap_ch", "dma", "mem_a", "mem_a");
    capChan.setMinBytes(64)
        .setMaxBytes(256)
        .setMaxDims(3)
        .setMaxStrideBytes(1024);
    check(capChan.checkDmaCapability(3, 1024, 64, error),
          "exact minBytes/maxDims/maxStrideBytes passes");
    check(capChan.checkDmaCapability(3, 1024, 256, error),
          "exact maxBytes passes");
    expectError(capChan.checkDmaCapability(3, 1024, 257, error), error,
                "payload out of bounds", "payload > maxBytes rejected");
  }
}

void testLegacyPlacementAndTransferCompatibility() {
  mlir::MLIRContext context;
  context.getOrLoadDialect<mlir::func::FuncDialect>();
  context.getOrLoadDialect<mlir::memref::MemRefDialect>();
  context.getOrLoadDialect<mlir::arith::ArithDialect>();
  context.getOrLoadDialect<mlir::taskflow::TaskflowDialect>();

  constexpr const char *kIr = R"mlir(
    func.func @compat(%arg0: tensor<4x4xf32>, %arg1: tensor<4x4xf32>) -> tensor<4x4xf32> {
      %0 = taskflow.task @T0 ins(%arg0 : tensor<4x4xf32>) : (tensor<4x4xf32>) -> (tensor<4x4xf32>) {
      ^bb0(%in: tensor<4x4xf32>):
        taskflow.yield %in : tensor<4x4xf32>
      }
      %1 = taskflow.task @T1 ins(%0, %arg1 : tensor<4x4xf32>, tensor<4x4xf32>)
          : (tensor<4x4xf32>, tensor<4x4xf32>) -> (tensor<4x4xf32>) {
      ^bb0(%lhs: tensor<4x4xf32>, %rhs: tensor<4x4xf32>):
        taskflow.yield %lhs : tensor<4x4xf32>
      }
      return %1 : tensor<4x4xf32>
    }
  )mlir";

  auto module = mlir::parseSourceString<mlir::ModuleOp>(kIr, &context);
  check(static_cast<bool>(module), "parsed MLIR module for PR #20 compat test");
  auto func = module->lookupSymbol<mlir::func::FuncOp>("compat");
  check(static_cast<bool>(func), "found @compat function");

  DataflowGraph graph;
  std::string error;
  check(graph.build(func, error), "built DataflowGraph for compat test");
  llvm::ArrayRef<TaskData> dataTable = graph.getData();
  check(dataTable.size() >= 2, "graph has at least 2 TaskData objects");

  const TaskData &tensorA = dataTable[0]; // 64 bytes (4*4*4)
  const TaskData &tensorB = dataTable[1]; // 64 bytes

  TargetArchitecture arch("pr20-compat", /*clockFreqMHz=*/1000.0);
  arch.addMemory(HardwareMemory("ddr", "dram", 4096, 64));
  arch.addMemory(HardwareMemory("sram0", "sram", 256, 64));
  arch.addMemory(HardwareMemory("sram1", "sram", 256, 64));

  HardwareChannel unicast("ddr_to_sram0", "dma", "ddr", "sram0");
  unicast.setMinBytes(16).setMaxBytes(256).setBandwidth(16.0);
  arch.addChannel(std::move(unicast));

  HardwareChannel bcast("tile_bcast", "stream", "tile_src", "tile_dst",
                        ChannelEndpointKind::ComputeUnit);
  bcast.setCommunicationMode(CommunicationMode::Broadcast)
      .setMaxFanout(2)
      .setBandwidth(32.0);
  // Also attach accessible compute units to memories for ComputeUnit channel.
  HardwareMemory srcMem("src_l1", "sram", 256, 64);
  srcMem.addAccessibleComputeUnit("tile_src");
  HardwareMemory dstMem0("dst_l1_0", "sram", 256, 64);
  dstMem0.addAccessibleComputeUnit("tile_dst");
  HardwareMemory dstMem1("dst_l1_1", "sram", 256, 64);
  dstMem1.addAccessibleComputeUnit("tile_dst");
  arch.addMemory(std::move(srcMem));
  arch.addMemory(std::move(dstMem0));
  arch.addMemory(std::move(dstMem1));
  arch.addChannel(std::move(bcast));

  BufferPlacement ddrA;
  BufferPlacement sram0A;
  BufferPlacement sram0B;
  BufferPlacement sram0Overlap;
  check(arch.placeData(tensorA, "ddr", 0, ddrA, error),
        "placeData places tensorA at ddr+0");
  check(arch.placeData(tensorA, "sram0", 0, sram0A, error),
        "placeData places tensorA at sram0+0");
  check(arch.placeData(tensorB, "sram0", 64, sram0B, error),
        "placeData places tensorB at sram0+64");
  check(arch.placeData(tensorB, "sram0", 0, sram0Overlap, error),
        "placeData allows placing second handle at sram0+0 prior to overlap check");

  check(arch.verifyCoexistingBuffers({sram0A, sram0B}, error),
        "non-overlapping buffers [0,64) and [64,128) coexist");
  expectError(arch.verifyCoexistingBuffers({sram0A, sram0Overlap}, error), error,
              "overlap", "overlapping buffers in sram0 rejected");

  const HardwareChannel *unicastPtr = arch.findChannel("ddr_to_sram0");
  check(unicastPtr != nullptr, "unicast channel found");
  check(arch.verifyTransfer(ddrA, sram0A, *unicastPtr, error),
        "verifyTransfer succeeds for matching data ddr -> sram0");
  expectError(arch.verifyTransfer(ddrA, sram0B, *unicastPtr, error), error,
              "different", "verifyTransfer rejects mismatched TaskData");

  BufferPlacement srcPlacement;
  BufferPlacement dstPlacement0;
  BufferPlacement dstPlacement1;
  check(arch.placeData(tensorA, "src_l1", 0, srcPlacement, error),
        "placed src_l1 buffer");
  check(arch.placeData(tensorA, "dst_l1_0", 0, dstPlacement0, error),
        "placed dst_l1_0 buffer");
  check(arch.placeData(tensorA, "dst_l1_1", 0, dstPlacement1, error),
        "placed dst_l1_1 buffer");
  const HardwareChannel *bcastPtr = arch.findChannel("tile_bcast");
  check(bcastPtr != nullptr, "broadcast channel found");
  check(arch.verifyBroadcastTransfer(srcPlacement,
                                     {dstPlacement0, dstPlacement1}, *bcastPtr,
                                     error),
        "verifyBroadcastTransfer succeeds for 1-to-2 broadcast");
  expectError(arch.verifyBroadcastTransfer(
                  srcPlacement, {dstPlacement0, dstPlacement1, dstPlacement0},
                  *bcastPtr, error),
              error, "maxFanout", "verifyBroadcastTransfer enforces maxFanout");
}

} // namespace

int main() {
  testMultiCgraGraph();
  testHeterogeneousDomainsBudgetsAndChannels();
  testValidationContracts();
  testRoutingCollisionOverflowAndEdgeCases();
  testLegacyPlacementAndTransferCompatibility();
  std::cout << "PASSED target-architecture-graph (" << checks << " checks)\n";
  return 0;
}
