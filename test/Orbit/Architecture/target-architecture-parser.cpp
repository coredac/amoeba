//===- target-architecture-parser.cpp - Unified TargetArchitecture tests --===//

#include "Orbit/Architecture/TargetArchitecture.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

using namespace mlir::taskflow;
namespace json = llvm::json;

namespace {

int checks = 0;

void check(bool condition, const char *message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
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

json::Object makeLayoutProfileJson() {
  return json::Object{
      {"name", "synthetic-sda-layout"},
      {"array_cols", 8},
      {"array_rows", 4},
      {"local_sram_banks", 8},
      {"vector_bus_bytes", 32},
      {"shared_sram_banks", 16},
      {"ddr_bandwidth_gbs", 32.0},
      {"host_pack_bandwidth_gbs", 8.0},
      {"bd_setup_us", 1.5},
      {"burst_efficiency_floor", 0.25},
      {"outer_dma_bd",
       json::Object{{"max_inner_dims", 3},
                    {"max_total_dims", 4},
                    {"num_bds", 16},
                    {"wrap_bits", 10},
                    {"step_bits", 20},
                    {"iter_size_bits", 6},
                    {"buffer_len_bits", 32},
                    {"address_align_bytes", 4},
                    {"max_burst_bytes", 256}}},
      {"shared_sram_bd",
       json::Object{{"max_inner_dims", 3},
                    {"max_total_dims", 4},
                    {"num_bds", 48},
                    {"wrap_bits", 10},
                    {"step_bits", 17},
                    {"iter_size_bits", 6},
                    {"buffer_len_bits", 17},
                    {"address_align_bytes", 4},
                    {"max_burst_bytes", 64},
                    {"num_locks", 64}}},
      {"local_sram_bd",
       json::Object{{"max_inner_dims", 2},
                    {"max_total_dims", 3},
                    {"num_bds", 16},
                    {"wrap_bits", 8},
                    {"step_bits", 13},
                    {"iter_size_bits", 6},
                    {"buffer_len_bits", 14},
                    {"address_align_bytes", 4},
                    {"max_burst_bytes", 32}}},
      {"program_mem_bytes", 16384},
      {"stack_reserve_bytes", 1024},
      {"noc_channels_per_edge", 4},
      {"reconfig_latency_ms", 0.35},
      {"bank_conflict_efficiency", 0.95},
      {"tile_dim_candidates", json::Array{16, 32, 64}},
      {"isa_primitives",
       json::Object{
           {"bf16",
            json::Object{{"m", 4},
                         {"k", 8},
                         {"n", 4},
                         {"macs_per_cycle", 128},
                         {"vector_lane_bits", 512},
                         {"accumulator_bits", 32}}},
           {"int8",
            json::Object{{"c_type", "int8_t"},
                         {"mac_r", 4},
                         {"mac_s", 8},
                         {"mac_t", 8},
                         {"m_align", 4},
                         {"k_align", 8},
                         {"n_align", 8},
                         {"zero_vec_len", 32},
                         {"element_bits", 8}}},
       }},
  };
}

json::Object makeFullArchJson() {
  return json::Object{
      {"name", "synthetic-sda-target"},
      {"clock_freq_mhz", 1000.0},
      {"array_cols", 8},
      {"array_rows", 4},
      {"layout_profile", makeLayoutProfileJson()},
      {"compute_capabilities",
       json::Object{
           {"engines",
            json::Array{json::Object{{"resource", "host_cpu"},
                                     {"memory", "ddr"},
                                     {"operations_per_cycle", 16.0}}}}}},
      {"domains",
       json::Array{
           json::Object{{"id", "chip"}, {"kind", "system"}},
           json::Object{{"id", "host"}, {"parent", "chip"}, {"kind", "host"}},
           json::Object{
               {"id", "fabric"}, {"parent", "chip"}, {"kind", "device"}},
           json::Object{{"id", "array"},
                        {"parent", "chip"},
                        {"kind", "spatial_array"},
                        {"coordinates", json::Object{{"col", 0}, {"row", 1}}}},
       }},
      {"resources",
       json::Array{
           json::Object{{"id", "host_cpu"},
                        {"kind", "compute"},
                        {"capacity", 2},
                        {"domain", "host"},
                        {"allocation_mode", "temporal"}},
           json::Object{{"id", "fabric_lut"},
                        {"kind", "shared"},
                        {"capacity", 10000},
                        {"domain", "fabric"},
                        {"allocation_mode", "spatial_static"}},
           json::Object{
               {"id", "fabric_engine"},
               {"kind", "compute"},
               {"capacity", 4},
               {"domain", "fabric"},
               {"shared_resources", json::Object{{"fabric_lut", 2000}}}},
           json::Object{{"id", "array_cores_budget"},
                        {"kind", "shared"},
                        {"capacity", 32},
                        {"domain", "array"},
                        {"allocation_mode", "spatial_temporal"}},
           json::Object{
               {"id", "array_core"},
               {"kind", "compute"},
               {"capacity", 32},
               {"domain", "array"},
               {"shared_resources", json::Object{{"array_cores_budget", 1}}}},
           json::Object{{"id", "dma"},
                        {"kind", "communication"},
                        {"capacity", 4},
                        {"domain", "chip"}},
       }},
      {"memories",
       json::Array{
           json::Object{
               {"id", "ddr"},
               {"kind", "dram"},
               {"domain", "host"},
               {"capacity_bytes", int64_t(1LL << 30)},
               {"alignment_bytes", 64},
               {"shared_bandwidth", true},
               {"accessible_resources", json::Array{"host_cpu"}},
               {"supported_port_counts", json::Array{2, 4}},
               {"controllers",
                json::Array{
                    json::Object{{"id", "mc0"},
                                 {"binding_tag", "MC0"},
                                 {"bank_id", 0},
                                 {"capacity_bytes", int64_t(512LL << 20)},
                                 {"reachable_ports", 2},
                                 {"concurrency_channels", 2},
                                 {"host_cacheable", true},
                                 {"bandwidth_bytes_per_ms", 16.0e6}},
                    json::Object{{"id", "mc1"},
                                 {"capacity_bytes", int64_t(512LL << 20)},
                                 {"reachable_ports", 2},
                                 {"concurrency_channels", 2},
                                 {"bandwidth_bytes_per_ms", 16.0e6}},
                }}},
           json::Object{{"id", "host_bo"},
                        {"kind", "system-bo"},
                        {"domain", "host"},
                        {"capacity_bytes", nullptr},
                        {"physical_channels", 2},
                        {"accessible_resources", json::Array{"host_cpu"}}},
           json::Object{{"id", "l2"},
                        {"kind", "shared-sram"},
                        {"domain", "array"},
                        {"capacity_bytes", 524288},
                        {"num_banks", 16},
                        {"accessible_resources", json::Array{"array_core"}}},
           json::Object{
               {"id", "l1"},
               {"kind", "local-sram"},
               {"domain", "array"},
               {"capacity_bytes", 65536},
               {"alignment_bytes", 16},
               {"num_banks", 8},
               {"bank_width_bytes", 16},
               {"read_ports", 2},
               {"write_ports", 1},
               {"access_cycles", 1.5},
               {"bandwidth_bytes_per_ms", 64.0e6},
               {"contention_penalty_per_extra_port", 0.25},
               {"accessor_latency_cycles",
                json::Object{{"array_core", 0.0}, {"neighbor", 1.0}}},
               {"accessible_resources", json::Array{"array_core"}}},
       }},
      {"links",
       json::Array{
           json::Object{{"id", "ddr_to_l2"},
                        {"source", "ddr"},
                        {"target", "l2"},
                        {"resource", "dma"},
                        {"domain", "chip"},
                        {"latency_ms", 0.01},
                        {"bandwidth_bytes_per_ms", 10.0e6},
                        {"min_bytes", 64},
                        {"max_bytes", int64_t(4LL * 1024 * 1024)},
                        {"max_dims", 4},
                        {"max_stride_bytes", int64_t(1048576)},
                        {"transfer_mode", "dma"},
                        {"static_resource_demands",
                         json::Object{{"fabric_lut", 2500}}}},
           json::Object{{"id", "l2_to_l1"},
                        {"source", "l2"},
                        {"target", "l1"},
                        {"resource", "dma"},
                        {"domain", "array"},
                        {"latency_ms", 0.002},
                        {"bandwidth_bytes_per_ms", 20.0e6},
                        {"transfer_mode", "streaming"},
                        {"comm_mode", "broadcast"},
                        {"max_fanout", 4},
                        {"ports_per_channel", 8},
                        {"initiation_interval_ms", 0.001},
                        {"fifo_depth_bytes", 4096},
                        {"supports_in_flight_relayout", true}},
           json::Object{{"id", "l1_cascade"},
                        {"source", "l1"},
                        {"target", "l1"},
                        {"resource", "dma"},
                        {"domain", "array"},
                        {"latency_ms", 0.0005},
                        {"bandwidth_bytes_per_ms", 64.0e6},
                        {"transfer_mode", "streaming"},
                        {"comm_mode", "cascade"}},
           json::Object{{"id", "l1_to_ddr"},
                        {"source", "l1"},
                        {"target", "ddr"},
                        {"resource", "dma"},
                        {"domain", "chip"},
                        {"latency_ms", 0.02},
                        {"bandwidth_bytes_per_ms", 5.0e6},
                        {"transfer_mode", "dma"}},
       }},
  };
}

void testPositiveParseAndQueries() {
  TargetArchitecture arch;
  std::string error;
  check(TargetArchitecture::parseJson(makeFullArchJson(), arch, error),
        ("parseJson failed: " + error).c_str());

  // Top-level fields & O(1) lookups.
  check(arch.getName() == "synthetic-sda-target", "arch name");
  check(arch.getClockFreqMHz() && std::fabs(*arch.getClockFreqMHz() - 1000.0) < 1e-6,
        "clock freq");
  check(arch.getArrayCols() == 8u && arch.getArrayRows() == 4u, "array shape");
  check(arch.getComputeCapabilities().has_value() &&
            arch.getComputeCapabilities()->getAsObject() != nullptr,
        "compute capabilities present");

  // Domains & ownership.
  const ResourceDomain *arrayDom = arch.findDomain("array");
  check(arrayDom != nullptr && arrayDom->parent == "chip" &&
            arrayDom->coordinates.at("row") == 1,
        "findDomain");
  check(arch.domainContains("chip", "array"), "chip contains array");
  check(arch.domainContains("array", "array"), "domain contains self");
  check(!arch.domainContains("host", "array"), "host does not contain array");
  check(!arch.domainContains("chip", "missing"), "unknown domain false");

  auto owner = arch.resourceOwner("array_core");
  check(owner.has_value() && *owner == "array", "resourceOwner");
  check(!arch.resourceOwner("ghost").has_value(), "unknown resourceOwner");

  // Memories: known & unknown capacity, controller-derived physicalChannels.
  const HardwareMemory *ddr = arch.findMemory("ddr");
  check(ddr != nullptr && ddr->getCapacityBytes() == (1ULL << 30), "ddr cap");
  check(ddr->getPhysicalChannels() == 4u, "derived physicalChannels from 2+2");
  check(ddr->getSharedBandwidth(), "ddr sharedBandwidth");
  check(ddr->getControllers().size() == 2 &&
            ddr->getControllers()[0].bindingTag == "MC0" &&
            ddr->getControllers()[0].bankId.has_value() &&
            *ddr->getControllers()[0].bankId == 0u &&
            ddr->getControllers()[0].reachablePorts == 2u &&
            ddr->getControllers()[0].hostCacheable &&
            std::fabs(ddr->getControllers()[0].bandwidthBytesPerMs - 16.0e6) <
                1e-6 &&
            ddr->getControllers()[1].bindingTag == "mc1" &&
            !ddr->getControllers()[1].bankId.has_value() &&
            ddr->getControllers()[1].reachablePorts == 2u &&
            !ddr->getControllers()[1].hostCacheable,
        "ddr controller fields parsed (explicit bank_id=0 and defaulted "
        "binding_tag / omitted bank_id)");

  const HardwareMemory *hostBo = arch.findMemory("host_bo");
  check(hostBo != nullptr && !hostBo->getCapacityBytes().has_value(),
        "unknown capacity is nullopt");
  check(hostBo->getPhysicalChannels() == 2u, "host_bo physicalChannels");

  const HardwareMemory *l1 = arch.findMemory("l1");
  check(l1 != nullptr && l1->getNumBanks() == 8u &&
            l1->getAccessCyclesFor("array_core") == 0.0 &&
            l1->getAccessCyclesFor("neighbor") == 1.0 &&
            l1->getAccessCyclesFor("other") == 1.5,
        "l1 per-unit access cycles");

  // Memory accessibility & pathfinding.
  check(arch.isMemoryAccessible("ddr", "host_cpu"), "host accesses ddr");
  check(!arch.isMemoryAccessible("l1", "host_cpu"), "host cannot access l1");
  check(!arch.isMemoryAccessible("ddr", "dma"), "transfer res not compute");

  std::vector<std::string> path;
  check(arch.findMemoryPath("ddr", "l1", path, error), "path ddr->l1");
  check(path.size() == 2 && path[0] == "ddr_to_l2" && path[1] == "l2_to_l1",
        "2-hop path");
  expectError(arch.findMemoryPath("ddr", "host_bo", path, error), error,
              "no transfer path", "unreachable memory");

  // Channels: DMA capability, streaming & DMA transfer cost estimation.
  const HardwareChannel *dmaCh = arch.findChannel("ddr_to_l2");
  check(dmaCh != nullptr && dmaCh->getTransferMode() == TransferMode::Dma &&
            dmaCh->getStaticResourceDemands().at("fabric_lut") == 2500,
        "dma channel fields");
  check(dmaCh->checkDmaCapability(4, 1048576, 65536, error), "dma cap valid");
  expectError(dmaCh->checkDmaCapability(5, 1024, 65536, error), error,
              "max_dims", "dma exceeds max_dims");
  expectError(dmaCh->checkDmaCapability(2, 2097152, 65536, error), error,
              "max_stride_bytes", "dma exceeds max_stride");
  expectError(dmaCh->checkDmaCapability(2, 1024, 32, error), error,
              "out of bounds", "dma below min_bytes");

  double startupMs = 0.0;
  double bodyMs = 0.0;
  auto dmaMs = dmaCh->estimateTransferMs(100000, &startupMs, &bodyMs);
  check(dmaMs.has_value() && std::fabs(startupMs - 0.01) < 1e-9 &&
            std::fabs(bodyMs - 0.01) < 1e-9 &&
            std::fabs(*dmaMs - 0.02) < 1e-9,
        "dma estimateTransferMs");

  const HardwareChannel *streamCh = arch.findChannel("l2_to_l1");
  check(streamCh != nullptr &&
            streamCh->getTransferMode() == TransferMode::Streaming &&
            streamCh->getCommunicationMode() == CommunicationMode::Broadcast &&
            streamCh->getMaxFanout() == 4u &&
            streamCh->getPortsPerChannel() == 8u &&
            streamCh->getFifoDepthBytes() == 4096u &&
            streamCh->getSupportsInFlightRelayout(),
        "streaming channel fields");

  // Pipeline II dominates when 16 tiles * 0.001 ms > 20000 B / 20e6 B/ms.
  auto streamMs =
      streamCh->estimateTransferMs(20000, &startupMs, &bodyMs, 16, &error);
  check(streamMs.has_value() && std::fabs(startupMs - 0.002) < 1e-9 &&
            std::fabs(bodyMs - 0.015) < 1e-9 &&
            std::fabs(*streamMs - 0.017) < 1e-9,
        "streaming II-bound estimateTransferMs");
  // Bandwidth dominates when payload is large (1e6 B / 20e6 B/ms = 0.05 ms).
  auto streamBwMs =
      streamCh->estimateTransferMs(1000000, &startupMs, &bodyMs, 16, &error);
  check(streamBwMs.has_value() && std::fabs(bodyMs - 0.05) < 1e-9 &&
            std::fabs(*streamBwMs - 0.052) < 1e-9,
        "streaming BW-bound estimateTransferMs");

  // Spatial budgets (static & spatial_temporal).
  std::map<std::string, uint64_t> usedSpatial;
  check(arch.checkStaticSpatialBudget(
            std::vector<std::map<std::string, uint64_t>>{
                {{"fabric_engine", 4}}},
            usedSpatial, error) &&
            usedSpatial.at("fabric_lut") == 8000,
        "4 * 2000 = 8000 <= 10000 LUT");
  check(arch.checkStaticSpatialBudget(
            std::vector<std::map<std::string, uint64_t>>{
                {{"fabric_engine", 3}}, {{"fabric_lut", 4000}}},
            usedSpatial, error) &&
            usedSpatial.at("fabric_lut") == 10000,
        "multi-group spatial_static exact fit");
  expectError(arch.checkStaticSpatialBudget(
                  std::vector<std::map<std::string, uint64_t>>{
                      {{"fabric_engine", 4}}, {{"fabric_lut", 2500}}},
                  usedSpatial, error),
              error, "spatial_static budget exceeded",
              "spatial_static overflow");

  std::map<std::string, uint64_t> slicePeak;
  check(arch.checkSpatialTemporalBudget(
            std::vector<std::vector<std::map<std::string, uint64_t>>>{
                {{{"array_core", 24}}}, {{{"array_core", 28}}}},
            slicePeak, error) &&
            slicePeak.at("array_cores_budget") == 28,
        "sequential slices reclaim spatial_temporal");
  expectError(
      arch.checkSpatialTemporalBudget(
          std::vector<std::vector<std::map<std::string, uint64_t>>>{
              {{{"array_core", 20}}, {{"array_core", 16}}}},
          slicePeak, error),
      error, "spatial_temporal budget exceeded",
      "co-resident slice overflow");

  check(arch.getLayoutProfileJson().has_value() &&
            arch.getLayoutProfileJson()->getAsObject() != nullptr,
        "layout_profile JSON preserved");
  const double bankEff = TargetArchitecture::computeBankConflictEfficiency(8, 4);
  check(bankEff > 0.25 && bankEff < 1.0,
        "computeBankConflictEfficiency in (0.25, 1)");

  // Print summary smoke test.
  std::string printed;
  llvm::raw_string_ostream os(printed);
  arch.print(os);
  check(printed.find("architecture synthetic-sda-target") != std::string::npos,
        "print summary");
}

void testMultiCgraHardwareGraphAndRouting() {
  // Models a 2x2 Multi-CGRA where 1 CGRA = 1 Compute node (with extensible ML
  // capability metadata for a CGRA II predictor), shared banked SRAM groups
  // attached via explicit Compute <-> Memory edges, inter-CGRA NoC edges, and
  // one disabled CGRA node (`cgra_2`) that Dijkstra routing must bypass.
  auto makeCgraCaps = [](int peRows, int peCols) {
    return json::Object{
        {"cost_model", "ml_ii_predictor"},
        {"pe_rows", peRows},
        {"pe_cols", peCols},
        {"num_registers", 32},
        {"ctrl_mem_items", 20},
        {"fu_types", json::Array{"add", "mul", "fadd", "fmul", "mem", "phi"}},
    };
  };

  json::Object root{
      {"name", "zeonica-multi-cgra-2x2"},
      {"clock_freq_mhz", 1000.0},
      {"array_cols", 2},
      {"array_rows", 2},
      {"domains",
       json::Array{
           json::Object{{"id", "chip"}, {"parent", ""}, {"kind", "device"}},
           json::Object{{"id", "cgra_dom_0"},
                        {"parent", "chip"},
                        {"kind", "cgra"},
                        {"coordinates", json::Object{{"x", 0}, {"y", 0}}}},
           json::Object{{"id", "cgra_dom_1"},
                        {"parent", "chip"},
                        {"kind", "cgra"},
                        {"coordinates", json::Object{{"x", 1}, {"y", 0}}}},
           json::Object{{"id", "cgra_dom_2"},
                        {"parent", "chip"},
                        {"kind", "cgra"},
                        {"coordinates", json::Object{{"x", 0}, {"y", 1}}}},
           json::Object{{"id", "cgra_dom_3"},
                        {"parent", "chip"},
                        {"kind", "cgra"},
                        {"coordinates", json::Object{{"x", 1}, {"y", 1}}}},
       }},
      {"resources",
       json::Array{
           json::Object{{"id", "cgra_0"},
                        {"kind", "compute"},
                        {"capacity", 1},
                        {"domain", "cgra_dom_0"},
                        {"allocation_mode", "spatial_temporal"},
                        {"reconfig_latency_ms", 0.02},
                        {"capabilities", makeCgraCaps(4, 4)}},
           json::Object{{"id", "cgra_1"},
                        {"kind", "compute"},
                        {"capacity", 1},
                        {"domain", "cgra_dom_1"},
                        {"allocation_mode", "spatial_temporal"},
                        {"capabilities", makeCgraCaps(4, 4)}},
           json::Object{{"id", "cgra_2"},
                        {"kind", "compute"},
                        {"capacity", 1},
                        {"domain", "cgra_dom_2"},
                        {"allocation_mode", "spatial_temporal"},
                        {"enabled", false},
                        {"capabilities", makeCgraCaps(4, 4)}},
           json::Object{{"id", "cgra_3"},
                        {"kind", "compute"},
                        {"capacity", 1},
                        {"domain", "cgra_dom_3"},
                        {"allocation_mode", "spatial_temporal"},
                        {"capabilities", makeCgraCaps(4, 4)}},
           json::Object{{"id", "dma_engine"},
                        {"kind", "communication"},
                        {"capacity", 2},
                        {"domain", "chip"}},
       }},
      {"memories",
       json::Array{
           // Shared banked SRAM group accessed directly via Compute<->Memory
           // edges (no `accessible_resources` duplication needed).
           json::Object{{"id", "sram_top"},
                        {"kind", "sram"},
                        {"domain", "chip"},
                        {"capacity_bytes", 131072},
                        {"alignment_bytes", 4},
                        {"num_banks", 4},
                        {"bank_width_bytes", 4},
                        {"access_cycles", 1}},
           json::Object{{"id", "sram_bot"},
                        {"kind", "sram"},
                        {"domain", "chip"},
                        {"capacity_bytes", 131072},
                        {"alignment_bytes", 4},
                        {"num_banks", 4},
                        {"bank_width_bytes", 4},
                        {"access_cycles", 1}},
           json::Object{{"id", "dram"},
                        {"kind", "dram"},
                        {"domain", "chip"},
                        {"capacity_bytes", 1073741824LL},
                        {"alignment_bytes", 64},
                        {"accessible_resources", json::Array{"cgra_0"}}},
       }},
      {"links",
       json::Array{
           // Explicit Compute <-> Memory direct access edges (with per-edge
           // latency and bandwidth).
           json::Object{{"id", "c0_sram_top"},
                        {"source", "cgra_0"},
                        {"target", "sram_top"},
                        {"source_kind", "compute"},
                        {"target_kind", "memory"},
                        {"latency_cycles", 1},
                        {"bandwidth_bytes_per_cycle", 32},
                        {"bidirectional", true}},
           json::Object{{"id", "c1_sram_top"},
                        {"source", "cgra_1"},
                        {"target", "sram_top"},
                        {"source_kind", "compute"},
                        {"target_kind", "memory"},
                        {"latency_cycles", 2},
                        {"bandwidth_bytes_per_cycle", 32},
                        {"bidirectional", true}},
           json::Object{{"id", "c3_sram_bot"},
                        {"source", "cgra_3"},
                        {"target", "sram_bot"},
                        {"source_kind", "compute"},
                        {"target_kind", "memory"},
                        {"latency_cycles", 1},
                        {"bandwidth_bytes_per_cycle", 32},
                        {"bidirectional", true}},
           // Inter-CGRA NoC mesh edges (Compute <-> Compute).
           json::Object{{"id", "noc_0_1"},
                        {"source", "cgra_0"},
                        {"target", "cgra_1"},
                        {"source_kind", "compute"},
                        {"target_kind", "compute"},
                        {"latency_cycles", 2},
                        {"bandwidth_bytes_per_cycle", 16},
                        {"fifo_depth_bytes", 256},
                        {"bidirectional", true}},
           json::Object{{"id", "noc_1_3"},
                        {"source", "cgra_1"},
                        {"target", "cgra_3"},
                        {"source_kind", "compute"},
                        {"target_kind", "compute"},
                        {"latency_cycles", 2},
                        {"bandwidth_bytes_per_cycle", 16},
                        {"bidirectional", true}},
           // Faster path through cgra_2, which is disabled -> must be bypassed.
           json::Object{{"id", "noc_0_2"},
                        {"source", "cgra_0"},
                        {"target", "cgra_2"},
                        {"source_kind", "compute"},
                        {"target_kind", "compute"},
                        {"latency_cycles", 1},
                        {"bandwidth_bytes_per_cycle", 64},
                        {"bidirectional", true}},
           json::Object{{"id", "noc_2_3"},
                        {"source", "cgra_2"},
                        {"target", "cgra_3"},
                        {"source_kind", "compute"},
                        {"target_kind", "compute"},
                        {"latency_cycles", 1},
                        {"bandwidth_bytes_per_cycle", 64},
                        {"bidirectional", true}},
           // Memory <-> Memory DMA edges to off-chip DRAM.
           json::Object{{"id", "dma_top_dram"},
                        {"source", "sram_top"},
                        {"target", "dram"},
                        {"resource", "dma_engine"},
                        {"latency_ms", 0.005},
                        {"bandwidth_bytes_per_ms", 16.0e6},
                        {"bidirectional", true}},
       }},
  };

  TargetArchitecture arch;
  std::string error;
  check(TargetArchitecture::parseJson(std::move(root), arch, error),
        ("parse Multi-CGRA hardware graph failed: " + error).c_str());

  // Verify extensible per-node capabilities (for ML cost model).
  const HardwareResource *c0 = arch.findResource("cgra_0");
  check(c0 != nullptr && c0->enabled && c0->reconfigLatencyMs &&
            std::fabs(*c0->reconfigLatencyMs - 0.02) < 1e-9,
        "cgra_0 enabled and reconfigLatencyMs parsed");
  check(c0->capabilities.has_value() &&
            c0->capabilities->getAsObject()->getString("cost_model") ==
                "ml_ii_predictor",
        "cgra_0 ML capability metadata preserved");

  // Direct memory accessibility unified across explicit edges and accessors.
  check(arch.isMemoryAccessible("sram_top", "cgra_0"),
        "cgra_0 accesses sram_top via edge");
  check(arch.isMemoryAccessible("sram_top", "cgra_1"),
        "cgra_1 shares sram_top via edge");
  check(!arch.isMemoryAccessible("sram_bot", "cgra_0"),
        "cgra_0 cannot directly access sram_bot");
  check(!arch.isMemoryAccessible("sram_top", "cgra_2"),
        "disabled cgra_2 cannot access memory");

  auto c1Mems = arch.getAccessibleMemories("cgra_1");
  check(c1Mems.size() == 1 && c1Mems[0].memoryName == "sram_top" &&
            c1Mems[0].channelName == "c1_sram_top" &&
            c1Mems[0].accessLatencyCycles &&
            std::fabs(*c1Mems[0].accessLatencyCycles - 2.0) < 1e-9,
        "getAccessibleMemories returns per-edge access latency");

  // Dijkstra routing across inter-CGRA NoC edges bypasses disabled `cgra_2`.
  GraphPathResult nocPath;
  check(arch.findMinLatencyPath("cgra_0", "cgra_3", 1024, nocPath, error),
        ("findMinLatencyPath cgra_0->cgra_3 failed: " + error).c_str());
  check(nocPath.channelIds.size() == 2 && nocPath.channelIds[0] == "noc_0_1" &&
            nocPath.channelIds[1] == "noc_1_3",
        "Dijkstra routes around disabled cgra_2 via noc_0_1 -> noc_1_3");
  // Each hop: (2 cyc + 1024 / 16 cyc) = 66 cyc = 0.000066 ms @ 1000 MHz -> 2 hops = 0.000132 ms.
  check(std::fabs(nocPath.totalLatencyMs - 0.000132) < 1e-9,
        "Dijkstra exact multi-hop NoC latency in ms");

  // Mixed Compute -> Memory -> Memory routing (`cgra_0 -> sram_top -> dram`).
  GraphPathResult offloadPath;
  check(arch.findMinLatencyPath("cgra_0", "dram", 4096, offloadPath, error),
        ("findMinLatencyPath cgra_0->dram failed: " + error).c_str());
  check(offloadPath.channelIds.size() == 2 &&
            offloadPath.channelIds[0] == "c0_sram_top" &&
            offloadPath.channelIds[1] == "dma_top_dram",
        "mixed Compute->Memory->Memory path found");

  // Routing from or to a disabled compute node fails closed.
  expectError(
      arch.findMinLatencyPath("cgra_2", "cgra_3", 64, nocPath, error), error,
      "unknown or disabled", "disabled endpoint rejected");
}

void testExternalLayoutProfileFile() {
  // Test parseJsonFile with relative external `layout_profile` file path.
  llvm::SmallString<256> tempDir;
  check(!llvm::sys::fs::createUniqueDirectory("orbit-arch-test", tempDir),
        "create temp dir");
  llvm::SmallString<256> layoutPath = tempDir;
  llvm::sys::path::append(layoutPath, "layout.json");
  llvm::SmallString<256> archPath = tempDir;
  llvm::sys::path::append(archPath, "target.json");

  {
    std::ofstream layoutOut(layoutPath.str().str());
    std::string serialized;
    llvm::raw_string_ostream los(serialized);
    los << json::Value(makeLayoutProfileJson());
    layoutOut << los.str();
  }
  {
    json::Object root = makeFullArchJson();
    root["layout_profile"] = "layout.json";
    std::ofstream archOut(archPath.str().str());
    std::string serialized;
    llvm::raw_string_ostream aos(serialized);
    aos << json::Value(std::move(root));
    archOut << aos.str();
  }

  TargetArchitecture loaded;
  std::string error;
  check(TargetArchitecture::parseJsonFile(archPath, loaded, error),
        ("parseJsonFile with external layout_profile failed: " + error)
            .c_str());
  check(loaded.getLayoutProfileJson().has_value() &&
            loaded.getLayoutProfileJson()->getAsObject() != nullptr,
        "external layout_profile loaded layout JSON");

  // Test bare profile name + aliases.json lookup via ancestor targets/layout/.
  llvm::SmallString<256> layoutDir = tempDir;
  llvm::sys::path::append(layoutDir, "targets", "layout");
  check(!llvm::sys::fs::create_directories(layoutDir), "create targets/layout");
  llvm::SmallString<256> nestedDir = tempDir;
  llvm::sys::path::append(nestedDir, "configs", "nested");
  check(!llvm::sys::fs::create_directories(nestedDir), "create nested dir");

  llvm::SmallString<256> namedProfilePath = layoutDir;
  llvm::sys::path::append(namedProfilePath, "generic_sda.json");
  llvm::SmallString<256> aliasesPath = layoutDir;
  llvm::sys::path::append(aliasesPath, "aliases.json");
  llvm::SmallString<256> nestedArchPath = nestedDir;
  llvm::sys::path::append(nestedArchPath, "target_named.json");
  {
    std::ofstream out(namedProfilePath.str().str());
    std::string serialized;
    llvm::raw_string_ostream os(serialized);
    os << json::Value(makeLayoutProfileJson());
    out << os.str();
  }
  {
    std::ofstream out(aliasesPath.str().str());
    out << R"({"sda_alias": "generic_sda"})";
  }
  {
    json::Object root = makeFullArchJson();
    root["layout_profile"] = "sda_alias";
    std::ofstream out(nestedArchPath.str().str());
    std::string serialized;
    llvm::raw_string_ostream os(serialized);
    os << json::Value(std::move(root));
    out << os.str();
  }

  TargetArchitecture loadedNamed;
  check(TargetArchitecture::parseJsonFile(nestedArchPath, loadedNamed, error),
        ("parseJsonFile with named layout_profile alias failed: " + error)
            .c_str());
  check(loadedNamed.getLayoutProfileJson().has_value() &&
            loadedNamed.getLayoutProfileJson()
                    ->getAsObject()
                    ->getString("name") == "synthetic-sda-layout",
        "ancestor targets/layout/ aliases.json resolved profile");

  llvm::sys::fs::remove_directories(tempDir);
}

void testFailClosedNegativeCases() {
  std::string error;
  TargetArchitecture out;

  // Strict per-object key whitelisting: reject unknown, misspelled, or
  // former-alias keys across all 6 JSON object scopes.
  for (const char *unknownRootKey :
       {"target", "channels", "layout_engine", "conversions",
        "synchronizations", "extensions", "clok_freq_mhz"}) {
    json::Object bad = makeFullArchJson();
    bad[unknownRootKey] = "unexpected";
    const std::string expected = std::string("unknown key '") + unknownRootKey +
                                 "' in target architecture root";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                expected.c_str(), "reject unknown root key");
  }
  for (const char *unknownDomainKey : {"role", "typo_domain_key"}) {
    json::Object bad = makeFullArchJson();
    (*bad.getArray("domains"))[0].getAsObject()->try_emplace(unknownDomainKey,
                                                             "unexpected");
    const std::string expected =
        std::string("unknown key '") + unknownDomainKey + "' in domain";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                expected.c_str(), "reject unknown domain key");
  }
  for (const char *unknownResourceKey :
       {"device", "role", "provenance_note", "capcity"}) {
    json::Object bad = makeFullArchJson();
    (*bad.getArray("resources"))[0].getAsObject()->try_emplace(
        unknownResourceKey, "unexpected");
    const std::string expected =
        std::string("unknown key '") + unknownResourceKey + "' in resource";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                expected.c_str(), "reject unknown resource key");
  }
  for (const char *unknownMemKey :
       {"accessible_compute_units", "accessible_devices", "channel_tags",
        "sp_tags", "bank_indices", "capacity_known", "provenance_note",
        "calibration", "num_bankz"}) {
    json::Object bad = makeFullArchJson();
    (*bad.getArray("memories"))[0].getAsObject()->try_emplace(unknownMemKey,
                                                              json::Array{});
    const std::string expected =
        std::string("unknown key '") + unknownMemKey + "' in memory";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                expected.c_str(), "reject unknown memory key");
  }
  for (const char *unknownCtrlKey :
       {"sp_tag", "reachable_axi_ports", "units", "provenance", "bank_idx",
        "relative_peak_weight", "unknown_ctrl_field"}) {
    json::Object bad = makeFullArchJson();
    auto *controllers =
        (*bad.getArray("memories"))[0].getAsObject()->getArray("controllers");
    (*(*controllers)[0].getAsObject())[unknownCtrlKey] = 1;
    const std::string expected =
        std::string("unknown key '") + unknownCtrlKey + "' in controller";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                expected.c_str(), "reject unknown controller key");
  }
  {
    json::Object bad = makeFullArchJson();
    auto *controllers =
        (*bad.getArray("memories"))[0].getAsObject()->getArray("controllers");
    (*(*controllers)[0].getAsObject())["binding_tag"] = "";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "'binding_tag' must be a non-empty string",
                "reject explicit empty controller binding_tag");
  }
  {
    json::Object bad = makeFullArchJson();
    auto *controllers =
        (*bad.getArray("memories"))[0].getAsObject()->getArray("controllers");
    (*(*controllers)[0].getAsObject())["binding_tag"] = 7;
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "expected string for 'binding_tag'",
                "reject non-string controller binding_tag");
  }
  {
    json::Object bad = makeFullArchJson();
    auto *controllers =
        (*bad.getArray("memories"))[0].getAsObject()->getArray("controllers");
    (*(*controllers)[0].getAsObject())["bank_id"] = -1;
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "invalid integer for 'bank_id'",
                "reject negative controller bank_id");
  }
  for (const char *unknownLinkKey :
       {"memory", "source_layout", "target_layout", "source_dtype",
        "target_dtype", "source_device", "target_device", "temporary_bytes",
        "provenance", "dma_profile_tag", "dma_tile", "latncy_ms"}) {
    json::Object bad = makeFullArchJson();
    (*bad.getArray("links"))[0].getAsObject()->try_emplace(unknownLinkKey,
                                                           "unexpected");
    const std::string expected =
        std::string("unknown key '") + unknownLinkKey + "' in link";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                expected.c_str(), "reject unknown link key");
  }
  {
    json::Object bad = makeFullArchJson();
    (*(*bad.getArray("links"))[0].getAsObject())["ports_per_channel"] = 0;
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "ports_per_channel", "reject zero ports_per_channel");
  }
  {
    json::Object bad = makeFullArchJson();
    (*(*bad.getArray("links"))[0].getAsObject())["ports_per_channel"] = "eight";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "ports_per_channel", "reject non-int ports_per_channel");
  }
  {
    json::Object bad = makeFullArchJson();
    auto *controllers =
        (*bad.getArray("memories"))[0].getAsObject()->getArray("controllers");
    (*(*controllers)[0].getAsObject())["host_cacheable"] = "yes";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "host_cacheable", "reject non-bool host_cacheable");
  }
  {
    json::Object bad = makeFullArchJson();
    (*(*bad.getArray("resources"))[5].getAsObject())["kind"] = "transfer";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "invalid resource 'dma'", "reject non-canonical transfer kind");
  }
  {
    json::Object bad = makeFullArchJson();
    (*(*bad.getArray("resources"))[3].getAsObject())["allocation_mode"] =
        "spatial_per_slice";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "invalid resource 'array_cores_budget'",
                "reject non-canonical spatial_per_slice mode");
  }

  // Reject cyclic domain hierarchy.
  {
    json::Object bad = makeFullArchJson();
    (*bad.getArray("domains"))[0].getAsObject()->try_emplace("parent", "host");
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "cyclic domain", "reject cyclic domains");
  }

  // Reject invalid/former-alias transfer_mode, node kinds, and comm_mode.
  {
    json::Object bad = makeFullArchJson();
    (*(*bad.getArray("links"))[0].getAsObject())["transfer_mode"] = "warp";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "invalid transfer_mode", "reject unknown transfer_mode");
  }
  {
    json::Object bad = makeFullArchJson();
    (*(*bad.getArray("links"))[0].getAsObject())["transfer_mode"] =
        "materialized";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "invalid transfer_mode 'materialized'",
                "reject former alias materialized");
  }
  {
    json::Object bad = makeFullArchJson();
    (*(*bad.getArray("links"))[0].getAsObject())["source_kind"] =
        "compute_unit";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "invalid source_kind 'compute_unit'",
                "reject former alias source_kind compute_unit");
  }
  {
    json::Object bad = makeFullArchJson();
    (*(*bad.getArray("links"))[0].getAsObject())["target_kind"] =
        "compute_unit";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "invalid target_kind 'compute_unit'",
                "reject former alias target_kind compute_unit");
  }
  {
    json::Object bad = makeFullArchJson();
    (*(*bad.getArray("links"))[0].getAsObject())["comm_mode"] = "telepathy";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "invalid comm_mode", "reject unknown comm_mode");
  }

  // Reject non-peer self-loop on DMA unicast link.
  {
    json::Object bad = makeFullArchJson();
    (*(*bad.getArray("links"))[3].getAsObject())["target"] = "l1";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "self-loop channel requires streaming/cascade",
                "reject DMA self-link");
  }

  // Reject uncalibrated non-zero payload estimate.
  HardwareChannel uncal("uncal", "dma", "ddr", "l1");
  uncal.setTimeUnit(TimeUnit::Milliseconds).setStartupLatency(0.01);
  check(!uncal.estimateTransferMs(1024, nullptr, nullptr, 1, &error).has_value(),
        "uncalibrated channel fails closed");
  check(error.find("uncalibrated") != std::string::npos, "uncal error message");

  // Structural/type rejection, required arrays, and output reset after failed
  // parseJson / parseJsonFile.
  {
    TargetArchitecture dirty("stale-arch");
    expectError(TargetArchitecture::parseJson(json::Value(42), dirty, error),
                error, "expected top-level JSON object", "non-object root");
    check(dirty.getName().empty(), "failed parseJson resets output");
  }
  {
    json::Object bad = makeFullArchJson();
    bad["name"] = 42;
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "'name' must be a string", "non-string name");
  }
  {
    json::Object bad = makeFullArchJson();
    bad.erase("resources");
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "'resources', 'memories', and 'links' arrays",
                "missing resources array");
  }
  {
    json::Object bad = makeFullArchJson();
    bad["resources"] = json::Array{};
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "must be non-empty", "empty resources array");
  }
  {
    json::Object bad = makeFullArchJson();
    bad["compute_capabilities"] = json::Array{};
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "'compute_capabilities' must be a JSON object",
                "non-object compute_capabilities");
  }
  {
    json::Object bad = makeFullArchJson();
    auto *link = (*bad.getArray("links"))[0].getAsObject();
    (*link)["latency_cycles"] = 4.0;
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "mixed channel time-unit keys",
                "conflicting latency_ms + latency_cycles");
  }
  {
    json::Object bad = makeFullArchJson();
    auto *link = (*bad.getArray("links"))[0].getAsObject();
    (*link)["bandwidth_bytes_per_cycle"] = 16.0;
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "mixed channel time-unit keys",
                "conflicting bandwidth_bytes_per_ms + bandwidth_bytes_per_cycle");
  }
  {
    json::Object bad = makeFullArchJson();
    auto *link = (*bad.getArray("links"))[0].getAsObject();
    link->erase("bandwidth_bytes_per_ms");
    (*link)["bandwidth_bytes_per_cycle"] = 16.0;
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "mixed channel time-unit keys",
                "mixed latency_ms + bandwidth_bytes_per_cycle");
  }
  {
    json::Object bad = makeFullArchJson();
    auto *link = (*bad.getArray("links"))[0].getAsObject();
    (*link)["time_unit"] = "us";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "contradicts latency/bandwidth suffixes",
                "time_unit=us contradicts _ms keys");
  }
  {
    json::Object bad = makeFullArchJson();
    auto *link = (*bad.getArray("links"))[0].getAsObject();
    link->erase("latency_ms");
    link->erase("bandwidth_bytes_per_ms");
    (*link)["time_unit"] = "ms";
    (*link)["latency_cycles"] = 4.0;
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "contradicts latency/bandwidth suffixes",
                "time_unit=ms contradicts latency_cycles");
  }
  {
    json::Object bad = makeFullArchJson();
    auto *link = (*bad.getArray("links"))[0].getAsObject();
    (*link)["source_kind"] = "register";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "invalid source_kind", "invalid source_kind");
  }
  {
    json::Object bad = makeFullArchJson();
    auto *link = (*bad.getArray("links"))[0].getAsObject();
    (*link)["time_unit"] = "minutes";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "invalid time_unit", "invalid time_unit");
  }
  {
    json::Object bad = makeFullArchJson();
    bad["layout_profile"] = 123;
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "'layout_profile' must be object or path",
                "wrong-type layout_profile");
  }
  {
    json::Object bad = makeFullArchJson();
    bad["layout_profile"] = "";
    expectError(TargetArchitecture::parseJson(std::move(bad), out, error), error,
                "layout profile path cannot be empty", "empty layout path");
  }

  // Table-driven negative tests covering every shared scalar/container reader
  // and malformed non-object entries in top-level/nested arrays.
  {
    struct ReaderNegativeCase {
      const char *label;
      const char *expectedDiagnostic;
      std::function<void(json::Object &)> mutate;
    };
    const std::vector<ReaderNegativeCase> readerCases = {
        {"missing required capacity", "missing required integer 'capacity'",
         [](json::Object &root) {
           (*root.getArray("resources"))[0].getAsObject()->erase("capacity");
         }},
        {"negative integer capacity", "invalid integer for 'capacity'",
         [](json::Object &root) {
           (*(*root.getArray("resources"))[0].getAsObject())["capacity"] = -5;
         }},
        {"non-number latency_ms", "invalid number for 'latency_ms'",
         [](json::Object &root) {
           (*(*root.getArray("links"))[0].getAsObject())["latency_ms"] = "fast";
         }},
        {"non-boolean enabled", "expected boolean for 'enabled'",
         [](json::Object &root) {
           (*(*root.getArray("resources"))[0].getAsObject())["enabled"] = "yes";
         }},
        {"non-string memory id", "expected string for 'id'",
         [](json::Object &root) {
           (*(*root.getArray("memories"))[0].getAsObject())["id"] = 99;
         }},
        {"non-array accessible_resources",
         "expected array for 'accessible_resources'",
         [](json::Object &root) {
           (*(*root.getArray("memories"))[0].getAsObject())
               ["accessible_resources"] = "host_cpu";
         }},
        {"empty entry in accessible_resources",
         "invalid string entry in 'accessible_resources'",
         [](json::Object &root) {
           (*(*root.getArray("memories"))[0].getAsObject())
               ["accessible_resources"] = json::Array{""};
         }},
        {"non-array supported_port_counts",
         "expected array for 'supported_port_counts'",
         [](json::Object &root) {
           (*(*root.getArray("memories"))[0].getAsObject())
               ["supported_port_counts"] = 4;
         }},
        {"zero entry in supported_port_counts",
         "invalid integer entry in 'supported_port_counts'",
         [](json::Object &root) {
           (*(*root.getArray("memories"))[0].getAsObject())
               ["supported_port_counts"] = json::Array{0};
         }},
        {"non-object shared_resources",
         "expected integer object for 'shared_resources'",
         [](json::Object &root) {
           (*(*root.getArray("resources"))[1].getAsObject())
               ["shared_resources"] = json::Array{};
         }},
        {"zero entry in shared_resources",
         "invalid entry in 'shared_resources'",
         [](json::Object &root) {
           (*(*root.getArray("resources"))[1].getAsObject())
               ["shared_resources"] = json::Object{{"stream_ports", 0}};
         }},
        {"non-object domains entry", "invalid domain entry",
         [](json::Object &root) { (*root.getArray("domains"))[0] = 42; }},
        {"non-object resources entry", "invalid resource entry",
         [](json::Object &root) { (*root.getArray("resources"))[0] = "bad"; }},
        {"non-object memories entry", "invalid memory entry",
         [](json::Object &root) { (*root.getArray("memories"))[0] = false; }},
        {"non-object controllers entry", "invalid memory controller entry",
         [](json::Object &root) {
           (*(*root.getArray("memories"))[0]
                 .getAsObject()
                 ->getArray("controllers"))[0] = 7;
         }},
        {"empty controllers array", "'controllers' must be a non-empty array",
         [](json::Object &root) {
           (*(*root.getArray("memories"))[0].getAsObject())["controllers"] =
               json::Array{};
         }},
        {"missing required controller bandwidth_bytes_per_ms",
         "missing required number 'bandwidth_bytes_per_ms'",
         [](json::Object &root) {
           (*(*(*root.getArray("memories"))[0]
                   .getAsObject()
                   ->getArray("controllers"))[0]
                 .getAsObject())
               .erase("bandwidth_bytes_per_ms");
         }},
        {"zero controller bandwidth_bytes_per_ms",
         "invalid number for 'bandwidth_bytes_per_ms'",
         [](json::Object &root) {
           (*(*(*root.getArray("memories"))[0]
                   .getAsObject()
                   ->getArray("controllers"))[0]
                 .getAsObject())["bandwidth_bytes_per_ms"] = 0.0;
         }},
        {"non-object links entry", "invalid channel entry",
         [](json::Object &root) { (*root.getArray("links"))[0] = 123; }},
    };
    for (const ReaderNegativeCase &testCase : readerCases) {
      json::Object bad = makeFullArchJson();
      testCase.mutate(bad);
      expectError(TargetArchitecture::parseJson(std::move(bad), out, error),
                  error, testCase.expectedDiagnostic, testCase.label);
    }
  }

  // Positive unit-consistent `time_unit: "us"` / `"ns"` and zero-as-unset
  // `max_dims` / `max_stride_bytes` with exact estimateTransferMs() verification.
  {
    json::Object alt = makeFullArchJson();
    alt["name"] = "unit-variant-arch";
    auto *link0 = (*alt.getArray("links"))[0].getAsObject();
    (*link0)["transfer_mode"] = "dma";
    link0->erase("latency_ms");
    link0->erase("bandwidth_bytes_per_ms");
    (*link0)["time_unit"] = "us";
    (*link0)["latency_us"] = 10.0;
    (*link0)["bandwidth_bytes_per_us"] = 1000.0;
    (*link0)["max_dims"] = 0;
    (*link0)["max_stride_bytes"] = 0;
    auto *link3 = (*alt.getArray("links"))[3].getAsObject();
    link3->erase("latency_ms");
    link3->erase("bandwidth_bytes_per_ms");
    (*link3)["time_unit"] = "ns";
    (*link3)["latency_ns"] = 500.0;
    (*link3)["bandwidth_bytes_per_ns"] = 4.0;
    TargetArchitecture parsedAlt;
    check(TargetArchitecture::parseJson(std::move(alt), parsedAlt, error),
          ("unit-variant parse failed: " + error).c_str());
    check(parsedAlt.getName() == "unit-variant-arch", "arch name preserved");
    const HardwareChannel *channel0 = parsedAlt.findChannel("ddr_to_l2");
    check(channel0 != nullptr &&
              channel0->getTimeUnit() == TimeUnit::Microseconds &&
              !channel0->getMaxDims().has_value() &&
              !channel0->getMaxStrideBytes().has_value(),
          "time_unit=us and zero-as-unset optional limits parsed");
    // 10 us + 2000 B / (1000 B/us) = 12 us = 0.012 ms.
    auto usEst = channel0->estimateTransferMs(2000, nullptr, nullptr, 1, &error);
    check(usEst && std::fabs(*usEst - 0.012) < 1e-12,
          "time_unit=us exact estimateTransferMs");
    const HardwareChannel *channel3 = parsedAlt.findChannel("l1_to_ddr");
    check(channel3 != nullptr &&
              channel3->getTimeUnit() == TimeUnit::Nanoseconds,
          "time_unit=ns parsed");
    // 500 ns + 2000 B / (4 B/ns) = 1000 ns = 0.001 ms.
    auto nsEst = channel3->estimateTransferMs(2000, nullptr, nullptr, 1, &error);
    check(nsEst && std::fabs(*nsEst - 0.001) < 1e-12,
          "time_unit=ns exact estimateTransferMs");
  }

  // parseJsonFile failure paths (unreadable file, malformed JSON) & output reset.
  {
    TargetArchitecture dirty("stale");
    expectError(TargetArchitecture::parseJsonFile(
                    "/nonexistent/path/orbit_missing_arch.json", dirty, error),
                error, "cannot read file", "unreadable arch file");
    check(dirty.getName().empty(), "failed parseJsonFile resets output");
  }
}

void testLayoutLookupPrecedenceAndErrors() {
  std::string error;
  llvm::SmallString<256> tempDir;
  check(!llvm::sys::fs::createUniqueDirectory("orbit-layout-prec", tempDir),
        "createUniqueDirectory for layout precedence");

  llvm::SmallString<256> envDir = tempDir;
  llvm::sys::path::append(envDir, "env_layouts");
  llvm::SmallString<256> ancestorLayoutDir = tempDir;
  llvm::sys::path::append(ancestorLayoutDir, "targets", "layout");
  llvm::SmallString<256> workDir = tempDir;
  llvm::sys::path::append(workDir, "sub");
  check(!llvm::sys::fs::create_directories(envDir) &&
            !llvm::sys::fs::create_directories(ancestorLayoutDir) &&
            !llvm::sys::fs::create_directories(workDir),
        "create layout test directories");

  auto writeText = [](llvm::StringRef filePath, llvm::StringRef contents) {
    std::ofstream stream(filePath.str());
    stream << contents.str();
  };

  // Nested aliases.json in envDir wins over ancestor targets/layout/.
  llvm::SmallString<256> envProfile = envDir;
  llvm::sys::path::append(envProfile, "from_env.json");
  writeText(envProfile, R"({"name": "env-profile"})");
  llvm::SmallString<256> envAliases = envDir;
  llvm::sys::path::append(envAliases, "aliases.json");
  writeText(envAliases, R"({"aliases": {"shared_alias": "from_env", "bad_alias": "../escape"}})");

  llvm::SmallString<256> rawFile = envDir;
  llvm::sys::path::append(rawFile, "raw_profile");
  writeText(rawFile, R"({"name": "raw-no-ext"})");

  llvm::SmallString<256> badJsonFile = envDir;
  llvm::sys::path::append(badJsonFile, "broken.json");
  writeText(badJsonFile, "{not valid json");

  llvm::SmallString<256> nonObjFile = envDir;
  llvm::sys::path::append(nonObjFile, "array_root.json");
  writeText(nonObjFile, "[1, 2, 3]");

  llvm::SmallString<256> ancestorProfile = ancestorLayoutDir;
  llvm::sys::path::append(ancestorProfile, "shared_alias.json");
  writeText(ancestorProfile, R"({"name": "ancestor-profile"})");

  // Save and set ORBIT_LAYOUT_TARGET_DIR, restoring afterward.
  const char *priorEnv = std::getenv("ORBIT_LAYOUT_TARGET_DIR");
  std::string savedEnv = priorEnv ? std::string(priorEnv) : std::string();
  const bool hadPriorEnv = priorEnv != nullptr;
  setenv("ORBIT_LAYOUT_TARGET_DIR", envDir.c_str(), 1);

  auto parseWithLayout = [&](llvm::StringRef layoutRef,
                             TargetArchitecture &outArch) {
    json::Object root = makeFullArchJson();
    root["layout_profile"] = layoutRef.str();
    return TargetArchitecture::parseJson(std::move(root), outArch, error,
                                         workDir);
  };

  TargetArchitecture loaded;
  check(parseWithLayout("shared_alias", loaded),
        ("env nested alias lookup failed: " + error).c_str());
  check(loaded.getLayoutProfileJson()->getAsObject()->getString("name") ==
            "env-profile",
        "ORBIT_LAYOUT_TARGET_DIR nested alias takes precedence over ancestor");

  check(parseWithLayout("raw_profile", loaded),
        ("raw filename fallback failed: " + error).c_str());
  check(loaded.getLayoutProfileJson()->getAsObject()->getString("name") ==
            "raw-no-ext",
        "raw filename without .json extension resolved");

  // Traversal alias "../escape" is ignored -> unresolved.
  expectError(parseWithLayout("bad_alias", loaded), error,
              "cannot read layout profile", "unsafe alias ignored");
  expectError(parseWithLayout("broken", loaded), error,
              "invalid JSON in layout profile", "malformed layout JSON");
  expectError(parseWithLayout("array_root", loaded), error,
              "layout profile file root must be a JSON object",
              "non-object layout root");
  expectError(parseWithLayout("nonexistent_profile", loaded), error,
              "cannot read layout profile", "unresolved layout name");

  // Malformed arch JSON file test.
  llvm::SmallString<256> badArchFile = workDir;
  llvm::sys::path::append(badArchFile, "bad_arch.json");
  writeText(badArchFile, "{invalid");
  expectError(TargetArchitecture::parseJsonFile(badArchFile, loaded, error),
              error, "invalid JSON in", "malformed arch JSON file");

  if (hadPriorEnv) {
    setenv("ORBIT_LAYOUT_TARGET_DIR", savedEnv.c_str(), 1);
  } else {
    unsetenv("ORBIT_LAYOUT_TARGET_DIR");
  }
  llvm::sys::fs::remove_directories(tempDir);
}

void testBackwardsCompatibleGraphApis() {
  TargetArchitecture arch("pr20-compat", 1000.0);
  arch.addMemory(HardwareMemory("dram", "dram", 1ULL << 20, 64));
  arch.addMemory(HardwareMemory("sram", "sram", 4096, 16)
                     .addAccessibleComputeUnit("tile_0"));

  HardwareChannel dma("dma", "dma", "dram", "sram");
  dma.setStartupLatency(10.0)
      .setBandwidth(32.0)
      .setTimeUnit(TimeUnit::Cycles)
      .setCommunicationMode(CommunicationMode::Broadcast)
      .setMaxFanout(2);
  uint32_t chIdx = arch.addChannel(std::move(dma));
  const HardwareChannel *ch = arch.getChannel(chIdx);
  check(ch != nullptr && ch->getClockFreqMHz() == 1000.0,
        "addChannel inherits default clockFreqMHz");

  // 10 cycles + 320 B / (32 B/cyc) = 20 cycles = 0.00002 ms @ 1000 MHz.
  auto cyc = ch->estimateTransferCycles(320);
  check(cyc && std::fabs(*cyc - 20.0) < 1e-9, "estimateTransferCycles");
  auto costNs = ch->estimateTransferCost(320, TimeUnit::Nanoseconds);
  check(costNs && std::fabs(costNs->value - 20.0) < 1e-9,
        "estimateTransferCost cycles->ns");
  auto estMs = ch->estimateTransferMs(320);
  check(estMs && std::fabs(*estMs - 2e-5) < 1e-12,
        "estimateTransferMs cycles->ms");

  std::string error;
  check(arch.validate(error), ("pr20 minimal validate: " + error).c_str());
  expectError(arch.verifyBroadcastTransfer(BufferPlacement{}, {}, *ch, error),
              error, "at least one target", "empty broadcast rejected");
}

void testDirectValidateControllerAndChannelInvariants() {
  std::string error;
  auto makeValidControllerMemory = []() {
    HardwareMemory memory("ddr", "dram", 1ULL << 30, 64);
    memory.setSupportedPortCounts({2, 4});
    MemoryController firstController;
    firstController.id = "mc0";
    firstController.bindingTag = "MC0";
    firstController.bankId = 0;
    firstController.reachablePorts = 4;
    firstController.concurrencyChannels = 2;
    firstController.bandwidthBytesPerMs = 16.0e6;
    MemoryController secondController;
    secondController.id = "mc1";
    secondController.bindingTag = "MC1";
    secondController.reachablePorts = 4;
    secondController.concurrencyChannels = 2;
    secondController.bandwidthBytesPerMs = 32.0e6;
    memory.setControllers({firstController, secondController});
    return memory;
  };
  auto validateMemory = [&](HardwareMemory memory, const char *needle,
                            const char *label) {
    TargetArchitecture arch("direct-validate");
    arch.addMemory(std::move(memory));
    expectError(arch.validate(error), error, needle, label);
  };

  {
    TargetArchitecture validArch("direct-validate-ok");
    validArch.addMemory(makeValidControllerMemory());
    check(validArch.validate(error),
          ("valid controller memory passes validate: " + error).c_str());
  }
  {
    HardwareMemory bad = makeValidControllerMemory();
    bad.getMutableControllers()[0].id.clear();
    validateMemory(std::move(bad), "invalid controller ''",
                   "empty controller id");
  }
  {
    HardwareMemory bad = makeValidControllerMemory();
    bad.getMutableControllers()[1].id = "mc0";
    validateMemory(std::move(bad), "invalid controller 'mc0'",
                   "duplicate controller id");
  }
  {
    HardwareMemory bad = makeValidControllerMemory();
    bad.getMutableControllers()[0].bindingTag.clear();
    validateMemory(std::move(bad), "invalid controller 'mc0'",
                   "empty controller bindingTag");
  }
  {
    HardwareMemory bad = makeValidControllerMemory();
    bad.getMutableControllers()[0].capacityBytes = 0;
    validateMemory(std::move(bad), "invalid controller 'mc0'",
                   "zero controller capacityBytes");
  }
  {
    HardwareMemory bad = makeValidControllerMemory();
    bad.getMutableControllers()[0].concurrencyChannels = 0;
    validateMemory(std::move(bad), "invalid controller 'mc0'",
                   "zero concurrencyChannels");
  }
  {
    HardwareMemory bad = makeValidControllerMemory();
    bad.getMutableControllers()[0].concurrencyChannels =
        std::numeric_limits<uint32_t>::max();
    bad.getMutableControllers()[1].concurrencyChannels = 1;
    check(bad.getPhysicalChannels() == std::numeric_limits<uint32_t>::max(),
          "getPhysicalChannels saturates at uint32_t max");
    validateMemory(std::move(bad), "concurrency_channels exceeds uint32_t",
                   "aggregate concurrencyChannels overflow");
  }
  for (double badBandwidth :
       {0.0, -10.0, std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity()}) {
    HardwareMemory bad = makeValidControllerMemory();
    bad.getMutableControllers()[0].bandwidthBytesPerMs = badBandwidth;
    validateMemory(std::move(bad), "invalid controller 'mc0'",
                   "invalid controller bandwidthBytesPerMs");
  }
  for (double badFloor :
       {0.0, -0.2, 1.5, std::numeric_limits<double>::quiet_NaN()}) {
    HardwareMemory bad = makeValidControllerMemory();
    bad.getMutableControllers()[0].singlePortFloor = badFloor;
    validateMemory(std::move(bad), "invalid controller 'mc0'",
                   "invalid controller singlePortFloor");
  }
  for (double badMinEff :
       {0.0, -0.1, 1.2, std::numeric_limits<double>::quiet_NaN()}) {
    HardwareMemory bad = makeValidControllerMemory();
    bad.getMutableControllers()[0].minEfficiency = badMinEff;
    validateMemory(std::move(bad), "invalid controller 'mc0'",
                   "invalid controller minEfficiency");
  }
  for (double badPenalty :
       {-0.05, std::numeric_limits<double>::quiet_NaN()}) {
    HardwareMemory bad = makeValidControllerMemory();
    bad.getMutableControllers()[0].contentionPenaltyPerExtraPort = badPenalty;
    validateMemory(std::move(bad), "invalid controller 'mc0'",
                   "invalid controller contentionPenaltyPerExtraPort");
  }
  {
    HardwareMemory bad = makeValidControllerMemory();
    bad.setSupportedPortCounts({0, 2});
    validateMemory(std::move(bad), "invalid or duplicate supported_port_counts",
                   "zero supported_port_counts");
  }
  {
    HardwareMemory bad = makeValidControllerMemory();
    bad.setSupportedPortCounts({2, 2});
    validateMemory(std::move(bad), "invalid or duplicate supported_port_counts",
                   "duplicate supported_port_counts");
  }
  {
    TargetArchitecture badChannelArch("bad-channel-arch");
    badChannelArch.addMemory(HardwareMemory("m0", "dram"));
    badChannelArch.addMemory(HardwareMemory("m1", "sram"));
    HardwareChannel zeroPortsChannel("bad_ch", "streaming", "m0", "m1");
    zeroPortsChannel.setPortsPerChannel(0);
    badChannelArch.addChannel(zeroPortsChannel);
    expectError(badChannelArch.validate(error), error,
                "invalid parameter on channel 'bad_ch'",
                "TargetArchitecture::validate rejects portsPerChannel == 0");
  }
}

// ---------------------------------------------------------------------------
// 8. Parametric coordinate-aware physical array & link-pattern expansion,
//    DMA-only staging reachability, torus wrapping, and derived domain views
// ---------------------------------------------------------------------------
void testPhysicalArrayExpansionRoutingAndBroadcast() {
  // 4x2 compute tile grid (with one defective tile excluded at (3,1)),
  // 4x1 DMA-only intermediate scratchpad row (no fake accessible_resources),
  // and sparse off-chip DMA only on columns [0, 3].
  json::Value spec = json::Object{
      {"name", "SparseSpatialArray"},
      {"clock_freq_mhz", 1000.0},
      {"array_cols", 4},
      {"array_rows", 2},
      {"domains",
       json::Array{
           json::Object{{"id", "chip"}, {"parent", ""}, {"kind", "chip"}},
           json::Object{
               {"id", "core_grid"}, {"parent", "chip"}, {"kind", "array"}},
           json::Object{{"id", "scratch_row"},
                        {"parent", "chip"},
                        {"kind", "scratchpad_row"}},
           json::Object{
               {"id", "shim_row"}, {"parent", "chip"}, {"kind", "io_row"}}}},
      {"resources",
       json::Array{json::Object{{"id", "host_cpu"},
                                {"kind", "compute"},
                                {"capacity", 2},
                                {"domain", "chip"},
                                {"allocation_mode", "temporal"}}}},
      {"memories",
       json::Array{json::Object{
           {"id", "dram"},
           {"kind", "dram"},
           {"domain", "chip"},
           {"capacity_bytes", 1073741824},
           {"alignment_bytes", 64},
           {"accessible_resources", json::Array{"host_cpu"}}}}},
      {"links", json::Array{}},
      {"arrays",
       json::Array{
           // Sparse off-chip DMA columns: only col 0 and col 3 have host DMA.
           json::Object{
               {"id", "sparse_shim"},
               {"domain", "shim_row"},
               {"domain_template",
                json::Object{{"id", "shim_{col}"}, {"kind", "io_tile"}}},
               {"axes", json::Array{json::Object{
                            {"name", "col"}, {"values", json::Array{0, 3}}}}},
               {"resources",
                json::Array{json::Object{{"id", "shim_dma_{col}"},
                                         {"kind", "communication"},
                                         {"capacity", 2},
                                         {"allocation_mode", "temporal"}}}}},
           // 4x1 DMA-only scratchpad row: no accessible_resources (staging).
           json::Object{
               {"id", "scratchpads"},
               {"domain", "scratch_row"},
               {"domain_template", json::Object{{"id", "scratch_tile_{col}"},
                                                {"kind", "scratchpad_tile"}}},
               {"axes", json::Array{json::Object{
                            {"name", "col"}, {"start", 0}, {"count", 4}}}},
               {"resources",
                json::Array{json::Object{{"id", "scratch_dma_{col}"},
                                         {"kind", "communication"},
                                         {"capacity", 4},
                                         {"allocation_mode", "temporal"}}}},
               {"memories",
                json::Array{json::Object{{"id", "scratch_{col}"},
                                         {"kind", "scratchpad"},
                                         {"capacity_bytes", 524288},
                                         {"alignment_bytes", 16},
                                         {"num_banks", 16}}}}},
           // 4x2 core array with defective tile (col=3, row=1) excluded.
           json::Object{
               {"id", "cores"},
               {"domain", "core_grid"},
               {"domain_template", json::Object{{"id", "core_tile_{col}_{row}"},
                                                {"kind", "compute_tile"}}},
               {"axes",
                json::Array{
                    json::Object{{"name", "col"}, {"start", 0}, {"count", 4}},
                    json::Object{{"name", "row"}, {"start", 0}, {"count", 2}}}},
               {"exclude_coordinates",
                json::Array{json::Object{{"col", 3}, {"row", 1}}}},
               {"resources",
                json::Array{
                    json::Object{{"id", "core_{col}_{row}"},
                                 {"kind", "compute"},
                                 {"capacity", 1},
                                 {"allocation_mode", "spatial_static"}},
                    json::Object{{"id", "local_bus_{col}_{row}"},
                                 {"kind", "communication"},
                                 {"capacity", 2},
                                 {"allocation_mode", "temporal"}}}},
               {"memories",
                json::Array{json::Object{
                    {"id", "l1_{col}_{row}"},
                    {"kind", "local_sram"},
                    {"capacity_bytes", 65536},
                    {"alignment_bytes", 32},
                    {"num_banks", 8},
                    {"accessible_resources",
                     json::Array{"core_{col}_{row}"}}}}}}}},
      {"link_patterns",
       json::Array{
           // DRAM <-> scratchpad ONLY on sparse shim columns [0, 3].
           json::Object{
               {"id", "dram_to_scratch"},
               {"axes", json::Array{json::Object{
                            {"name", "col"}, {"values", json::Array{0, 3}}}}},
               {"link", json::Object{{"id", "dram_to_scratch_{col}"},
                                     {"source", "dram"},
                                     {"target", "scratch_{col}"},
                                     {"resource", "shim_dma_{col}"},
                                     {"latency_us", 2.0},
                                     {"bandwidth_bytes_per_us", 16000.0},
                                     {"bidirectional", true}}}},
           // East-West neighbor links between adjacent scratchpads.
           json::Object{
               {"id", "scratch_ew"},
               {"axes", json::Array{json::Object{
                            {"name", "col"}, {"start", 0}, {"count", 4}}}},
               {"skip_missing_endpoints", true},
               {"link", json::Object{{"id", "scratch_ew_{col}"},
                                     {"source", "scratch_{col}"},
                                     {"target", "scratch_{col+1}"},
                                     {"resource", "scratch_dma_{col}"},
                                     {"transfer_mode", "streaming"},
                                     {"comm_mode", "neighbor_shared"},
                                     {"latency_cycles", 4.0},
                                     {"bandwidth_bytes_per_cycle", 16.0},
                                     {"bidirectional", true}}}},
           // Column-scoped broadcast from scratchpad (col) to L1 (col, row).
           json::Object{
               {"id", "scratch_to_l1_bc"},
               {"axes",
                json::Array{
                    json::Object{{"name", "col"}, {"start", 0}, {"count", 4}},
                    json::Object{{"name", "row"}, {"start", 0}, {"count", 2}}}},
               {"skip_missing_endpoints", true},
               {"link", json::Object{{"id", "scratch_to_l1_{col}_{row}"},
                                     {"source", "scratch_{col}"},
                                     {"target", "l1_{col}_{row}"},
                                     {"resource", "scratch_dma_{col}"},
                                     {"transfer_mode", "streaming"},
                                     {"comm_mode", "broadcast"},
                                     {"max_fanout", 4},
                                     {"latency_cycles", 10.0},
                                     {"bandwidth_bytes_per_cycle", 4.0}}}}}}};

  TargetArchitecture arch;
  std::string error;
  check(TargetArchitecture::parseJson(spec, arch, error),
        ("parametric physical array spec parses cleanly: " + error).c_str());

  // Verify exact expanded physical counts.
  check(arch.findMemory("scratch_1") != nullptr, "expanded scratch_1 exists");
  check(arch.findMemory("scratch_1")->getAccessibleComputeUnits().empty(),
        "DMA-only scratchpad needs no fake accessible_resources");
  check(arch.findMemory("l1_3_0") != nullptr, "non-excluded tile l1_3_0 exists");
  check(arch.findMemory("l1_3_1") == nullptr, "excluded tile l1_3_1 omitted");
  check(arch.findResource("shim_dma_0") != nullptr &&
            arch.findResource("shim_dma_3") != nullptr &&
            arch.findResource("shim_dma_1") == nullptr,
        "sparse shim DMA only instantiated on cols [0, 3]");

  // Verify coordinate lookup & derived coarse-grained domain summaries.
  auto coordHit = arch.findDomainsAtCoordinate("core_grid",
                                               {{"col", 1}, {"row", 0}});
  check(coordHit.size() == 1 && coordHit[0]->id == "core_tile_1_0",
        "findDomainsAtCoordinate resolves exact physical tile domain");
  check(arch.findDomainsAtCoordinate("core_grid", {{"col", 3}, {"row", 1}})
            .empty(),
        "excluded coordinate absent from findDomainsAtCoordinate");
  check(arch.findResourcesInDomain("core_grid", "compute").size() == 7,
        "findResourcesInDomain returns 7 active physical cores");
  check(arch.findMemoriesInDomain("scratch_row").size() == 4,
        "findMemoriesInDomain returns 4 scratchpad tiles");

  DomainSubtreeSummary coreSummary = arch.summarizeDomainSubtree("core_grid");
  check(coreSummary.computeResourceCount == 7 &&
            coreSummary.totalComputeCapacity == 7 &&
            coreSummary.memoryNodeCount == 7 &&
            coreSummary.totalMemoryCapacityBytes == 7ULL * 65536ULL &&
            coreSummary.minMemoryCapacityBytes == 65536ULL,
        "summarizeDomainSubtree derives aggregate and per-tile core metrics");

  DomainSubtreeSummary scratchSummary =
      arch.summarizeDomainSubtree("scratch_row");
  check(scratchSummary.computeResourceCount == 0 &&
            scratchSummary.communicationResourceCount == 4 &&
            scratchSummary.memoryNodeCount == 4 &&
            scratchSummary.totalMemoryCapacityBytes == 4ULL * 524288ULL &&
            scratchSummary.minMemoryCapacityBytes == 524288ULL,
        "summarizeDomainSubtree derives scratchpad row metrics");

  // Verify physical asymmetric routing: col 1 has no Shim DMA, so DRAM -> l1_1_0
  // must route through col 0 Shim -> scratch_0 -> scratch_1 -> l1_1_0.
  GraphPathResult path;
  check(arch.findMinLatencyPath("dram", "l1_1_0", 4096, path, error),
        ("multi-hop path through sparse shim and neighbor scratchpad: " + error)
            .c_str());
  check(path.channelIds.size() == 3 &&
            path.channelIds[0] == "dram_to_scratch_0" &&
            path.channelIds[1] == "scratch_ew_0" &&
            path.channelIds[2] == "scratch_to_l1_1_0",
        "exact 3-hop physical route through sparse shim col 0");

  // Column-scoped broadcast link exists for col 1, not cross-column col 2.
  check(arch.findChannel("scratch_to_l1_1_0") != nullptr &&
            arch.findChannel("scratch_to_l1_1_1") != nullptr,
        "column-local broadcast links exist for (1,0) and (1,1)");
  check(arch.findChannel("scratch_to_l1_3_1") == nullptr,
        "skip_missing_endpoints omits link to excluded tile (3,1)");

  // Torus wrap_axes test on a 2x2 PE mesh.
  json::Value torusSpec = json::Object{
      {"name", "Torus2x2"},
      {"clock_freq_mhz", 1000.0},
      {"domains",
       json::Array{
           json::Object{{"id", "mesh"}, {"parent", ""}, {"kind", "array"}}}},
      {"resources", json::Array{}},
      {"memories", json::Array{}},
      {"links", json::Array{}},
      {"arrays",
       json::Array{json::Object{
           {"id", "pes"},
           {"domain", "mesh"},
           {"domain_template",
            json::Object{{"id", "pe_dom_{x}_{y}"}, {"kind", "tile"}}},
           {"axes",
            json::Array{
                json::Object{{"name", "x"}, {"start", 0}, {"count", 2}},
                json::Object{{"name", "y"}, {"start", 0}, {"count", 2}}}},
           {"resources",
            json::Array{
                json::Object{{"id", "pe_{x}_{y}"},
                             {"kind", "compute"},
                             {"capacity", 1}},
                json::Object{{"id", "router_{x}_{y}"},
                             {"kind", "communication"},
                             {"capacity", 4}}}},
           {"memories",
            json::Array{json::Object{
                {"id", "mem_{x}_{y}"},
                {"capacity_bytes", 16384},
                {"accessible_resources", json::Array{"pe_{x}_{y}"}}}}}}}},
      {"link_patterns",
       json::Array{json::Object{
           {"id", "east_torus"},
           {"axes",
            json::Array{
                json::Object{{"name", "x"}, {"start", 0}, {"count", 2}},
                json::Object{{"name", "y"}, {"start", 0}, {"count", 2}}}},
           {"wrap_axes", json::Array{"x"}},
           {"link", json::Object{{"id", "east_{x}_{y}"},
                                 {"source", "mem_{x}_{y}"},
                                 {"target", "mem_{x+1}_{y}"},
                                 {"resource", "router_{x}_{y}"},
                                 {"latency_cycles", 1.0},
                                 {"bandwidth_bytes_per_cycle", 8.0}}}}}}};
  TargetArchitecture torusArch;
  check(TargetArchitecture::parseJson(torusSpec, torusArch, error),
        ("torus wrap_axes spec parses cleanly: " + error).c_str());
  const HardwareChannel *wrapEdge = torusArch.findChannel("east_1_0");
  check(wrapEdge != nullptr && wrapEdge->getSource() == "mem_1_0" &&
            wrapEdge->getTarget() == "mem_0_0",
        "wrap_axes wraps x=1+1 back to x=0");
}

void testArrayAndLinkPatternFailClosedNegativeCases() {
  auto makeBase = []() {
    return json::Object{
        {"name", "NegArrayBase"},
        {"domains",
         json::Array{
             json::Object{{"id", "root"}, {"parent", ""}, {"kind", "chip"}}}},
        {"resources",
         json::Array{json::Object{{"id", "cpu"},
                                  {"kind", "compute"},
                                  {"capacity", 1},
                                  {"domain", "root"}},
                     json::Object{{"id", "dma"},
                                  {"kind", "communication"},
                                  {"capacity", 1},
                                  {"domain", "root"}}}},
        {"memories",
         json::Array{json::Object{
             {"id", "dram"},
             {"capacity_bytes", 1048576},
             {"domain", "root"},
             {"accessible_resources", json::Array{"cpu"}}}}},
        {"links", json::Array{}}};
  };

  auto expectFail = [&](const json::Value &v, const char *needle,
                        const char *label) {
    TargetArchitecture arch;
    std::string err;
    expectError(TargetArchitecture::parseJson(v, arch, err), err, needle,
                label);
  };

  // Unknown key in array.
  {
    json::Object root = makeBase();
    root["arrays"] = json::Array{json::Object{
        {"id", "a0"},
        {"axes",
         json::Array{json::Object{{"name", "x"}, {"start", 0}, {"count", 2}}}},
        {"bogus", 1},
        {"resources",
         json::Array{json::Object{{"id", "r_{x}"},
                                  {"kind", "shared"},
                                  {"capacity", 1}}}}}};
    expectFail(json::Value(std::move(root)), "unknown key 'bogus' in array",
               "unknown key in array");
  }
  // Axis mixing values and start/count.
  {
    json::Object root = makeBase();
    root["arrays"] = json::Array{json::Object{
        {"id", "a0"},
        {"axes",
         json::Array{json::Object{{"name", "x"},
                                  {"start", 0},
                                  {"count", 2},
                                  {"values", json::Array{0, 1}}}}},
        {"resources",
         json::Array{json::Object{{"id", "r_{x}"},
                                  {"kind", "shared"},
                                  {"capacity", 1}}}}}};
    expectFail(json::Value(std::move(root)), "cannot mix 'values' with range",
               "axis mixing values and range");
  }
  // Unknown template placeholder.
  {
    json::Object root = makeBase();
    root["arrays"] = json::Array{json::Object{
        {"id", "a0"},
        {"axes",
         json::Array{json::Object{{"name", "col"}, {"start", 0}, {"count", 2}}}},
        {"resources",
         json::Array{json::Object{{"id", "r_{cl}"},
                                  {"kind", "shared"},
                                  {"capacity", 1}}}}}};
    expectFail(json::Value(std::move(root)), "unknown axis placeholder '{cl}'",
               "unknown template placeholder");
  }
  // Runaway grid size guard.
  {
    json::Object root = makeBase();
    root["arrays"] = json::Array{json::Object{
        {"id", "huge"},
        {"axes",
         json::Array{
             json::Object{{"name", "x"}, {"start", 0}, {"count", 1000}},
             json::Object{{"name", "y"}, {"start", 0}, {"count", 1000}}}},
        {"resources",
         json::Array{json::Object{{"id", "r_{x}_{y}"},
                                  {"kind", "shared"},
                                  {"capacity", 1}}}}}};
    expectFail(json::Value(std::move(root)), "exceeds limit",
               "runaway grid expansion rejected");
  }
  // wrap_axes referencing non-range values axis.
  {
    json::Object root = makeBase();
    root["link_patterns"] = json::Array{json::Object{
        {"axes", json::Array{json::Object{{"name", "c"},
                                          {"values", json::Array{0, 2}}}}},
        {"wrap_axes", json::Array{"c"}},
        {"link", json::Object{{"id", "l_{c}"},
                              {"source", "dram"},
                              {"target", "dram"},
                              {"resource", "dma"},
                              {"transfer_mode", "streaming"}}}}};
    expectFail(json::Value(std::move(root)), "non-range axis 'c'",
               "wrap_axes rejects values axis");
  }
  // skip_missing_endpoints: false fails closed on boundary target.
  {
    json::Object root = makeBase();
    root["arrays"] = json::Array{json::Object{
        {"id", "mems"},
        {"axes",
         json::Array{json::Object{{"name", "c"}, {"start", 0}, {"count", 2}}}},
        {"memories", json::Array{json::Object{
                         {"id", "m_{c}"},
                         {"capacity_bytes", 1024},
                         {"accessible_resources", json::Array{"cpu"}}}}}}};
    root["link_patterns"] = json::Array{json::Object{
        {"axes",
         json::Array{json::Object{{"name", "c"}, {"start", 0}, {"count", 2}}}},
        {"skip_missing_endpoints", false},
        {"link", json::Object{{"id", "e_{c}"},
                              {"source", "m_{c}"},
                              {"target", "m_{c+1}"},
                              {"resource", "dma"}}}}};
    expectFail(json::Value(std::move(root)),
               "invalid channel target endpoint 'm_2'",
               "missing boundary endpoint rejected when skip_missing_endpoints=false");
  }
  // Unknown key inside link_pattern.link rejected even when skip_missing_endpoints=true.
  {
    json::Object root = makeBase();
    root["link_patterns"] = json::Array{json::Object{
        {"axes",
         json::Array{json::Object{{"name", "c"}, {"start", 0}, {"count", 1}}}},
        {"skip_missing_endpoints", true},
        {"link", json::Object{{"id", "e_{c}"},
                              {"source", "missing_{c}"},
                              {"target", "dram"},
                              {"resource", "dma"},
                              {"bad_key", 1}}}}};
    expectFail(json::Value(std::move(root)), "unknown key 'bad_key' in link",
               "unknown key in link_pattern.link rejected even when skipped");
  }
  // Disconnected memory island (linked to each other, zero compute reachability)
  // still fails closed.
  {
    json::Object root = makeBase();
    root["memories"].getAsArray()->push_back(
        json::Object{{"id", "island_a"}, {"capacity_bytes", 1024}});
    root["memories"].getAsArray()->push_back(
        json::Object{{"id", "island_b"}, {"capacity_bytes", 1024}});
    root["links"] = json::Array{json::Object{{"id", "island_link"},
                                             {"source", "island_a"},
                                             {"target", "island_b"},
                                             {"resource", "dma"}}};
    expectFail(json::Value(std::move(root)),
               "requires accessible_resources or a direct compute<->memory",
               "disconnected memory island rejected");
  }
}

} // namespace

int main() {
  testPositiveParseAndQueries();
  testMultiCgraHardwareGraphAndRouting();
  testExternalLayoutProfileFile();
  testFailClosedNegativeCases();
  testLayoutLookupPrecedenceAndErrors();
  testBackwardsCompatibleGraphApis();
  testDirectValidateControllerAndChannelInvariants();
  testPhysicalArrayExpansionRoutingAndBroadcast();
  testArrayAndLinkPatternFailClosedNegativeCases();
  std::cout << "PASS: target-architecture-parser (" << checks << " checks)\n";
  return 0;
}
