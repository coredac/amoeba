//===- memory-controller-model.cpp - Multi-controller striping tests ------===//

#include "Orbit/Search/MemoryControllerModel.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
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

MemoryController makeController(std::string id, std::string bindingTag,
                                std::optional<uint32_t> bankId,
                                uint32_t reachablePorts,
                                uint32_t concurrencyChannels,
                                double bandwidthBytesPerMs,
                                double singlePortFloor = 1.0,
                                double contentionPenalty = 0.0,
                                double minEfficiency = 0.2,
                                bool auxTrafficAllowed = true,
                                bool hostCacheable = false) {
  MemoryController controller;
  controller.id = std::move(id);
  controller.bindingTag = std::move(bindingTag);
  controller.bankId = bankId;
  controller.reachablePorts = reachablePorts;
  controller.concurrencyChannels = concurrencyChannels;
  controller.bandwidthBytesPerMs = bandwidthBytesPerMs;
  controller.singlePortFloor = singlePortFloor;
  controller.contentionPenaltyPerExtraPort = contentionPenalty;
  controller.minEfficiency = minEfficiency;
  controller.auxTrafficAllowed = auxTrafficAllowed;
  controller.hostCacheable = hostCacheable;
  return controller;
}

HardwareMemory makeAsymmetricPeakMemory() {
  HardwareMemory memory("ddr", "dram", 1ULL << 30, 64);
  memory.setSupportedPortCounts({2, 4, 8});
  memory.setControllers({
      makeController("mc_fast", "MEM_FAST", 2, 4, 3, 20.0e6, 0.65, 0.35, 0.2,
                     /*auxTrafficAllowed=*/true),
      makeController("mc_slow", "MEM_SLOW", 0, 4, 2, 10.0e6, 0.6, 0.3, 0.2,
                     /*auxTrafficAllowed=*/false),
  });
  return memory;
}

void testAsymmetricStripingAndAuxSelection() {
  HardwareMemory memory = makeAsymmetricPeakMemory();
  std::string error;

  check(hasDeclarativeControllers(memory), "hasDeclarativeControllers");
  check(memory.getPhysicalChannels() == 5u,
        "physicalChannels derived from 3 + 2");

  // Resolve supported port counts intersection.
  std::vector<uint32_t> ports = resolveSupportedPortCounts(memory, {1, 2, 4});
  check(ports.size() == 2 && ports[0] == 2 && ports[1] == 4,
        "supported port intersection");

  // Enumerate 4-port plans (unpruned vs pruned).
  std::vector<MemoryStripingPlan> allPlans;
  check(enumerateMemoryStripingPlans(memory, 4, allPlans, error,
                                     /*pruneDominated=*/false),
        ("enumerate unpruned failed: " + error).c_str());
  check(allPlans.size() == 5, "5 partitions of 4 across 2 controllers");

  // Best 4-port plan splits 3 ports on fast (20e6, 3 ch) + 1 on slow (10e6).
  // Hand derivation:
  //   mc_fast: P=3==C=3 -> eff=1.0, effBw=20e6, load=0.75 -> tf = 0.75/20e6 = 3.75e-8
  //   mc_slow: P=1, C=2, floor=0.6 -> eff=0.6+0.4*0.5=0.8, effBw=8e6, load=0.25 -> tf = 3.125e-8
  //   bottleneck=mc_fast, effectiveTotalBw = 1 / 3.75e-8 = 26,666,666.666... B/ms.
  MemoryStripingPlan best;
  check(planMemoryControllerStriping(memory, 4, best, error),
        ("planMemoryControllerStriping failed: " + error).c_str());
  check(best.planId == "p4_mc_fastx3_mc_slowx1", "optimal asymmetric 3+1 split");
  check(best.activeControllers == 2 && best.totalPorts == 4, "active & total");
  check(best.bottleneckControllerId == "mc_fast", "bottleneck is mc_fast");
  checkNear(best.effectiveTotalBandwidthBytesPerMs, 20.0e6 / 0.75, 1e-2,
            "exact 3+1 asymmetric effective bandwidth");
  check(best.controllerLoads.size() == 2, "2 controller load summaries");
  checkNear(best.controllerLoads[0].peakBandwidthBytesPerMs, 20.0e6, 1e-3,
            "mc_fast peakBandwidthBytesPerMs=20e6");
  checkNear(best.controllerLoads[0].efficiency, 1.0, 1e-12, "mc_fast eff=1");
  checkNear(best.controllerLoads[0].effectiveBandwidthBytesPerMs, 20.0e6, 1e-3,
            "mc_fast effBw=20e6");
  check(!best.controllerLoads[0].saturated, "mc_fast not saturated at 3");
  checkNear(best.controllerLoads[1].efficiency, 0.8, 1e-12, "mc_slow eff=0.8");
  checkNear(best.controllerLoads[1].effectiveBandwidthBytesPerMs, 8.0e6, 1e-3,
            "mc_slow effBw=8e6");
  check(!best.controllerLoads[1].saturated, "mc_slow not saturated at 1");
  check(best.portBindings.size() == 4, "4 atomic port bindings");
  // Interleaved round-robin port binding order: fast, slow, fast, fast.
  check(best.portBindings[0] == MemoryPortBinding{0, "mc_fast", "MEM_FAST", 2},
        "port 0 atomic binding");
  check(best.portBindings[1] == MemoryPortBinding{1, "mc_slow", "MEM_SLOW", 0},
        "port 1 atomic binding");
  check(best.portBindings[2] == MemoryPortBinding{2, "mc_fast", "MEM_FAST", 2},
        "port 2 atomic binding");
  check(best.portBindings[3] == MemoryPortBinding{3, "mc_fast", "MEM_FAST", 2},
        "port 3 atomic binding");
  // Aux traffic must land on mc_fast because mc_slow has auxTrafficAllowed=false
  // and mc_fast still has 1 free reachable port (3 < 4).
  check(best.auxBinding.has_value() &&
            best.auxBinding->controllerId == "mc_fast" &&
            best.auxBinding->bindingTag == "MEM_FAST" &&
            best.auxBinding->bankId == std::optional<uint32_t>(2u),
        "aux controller respects auxTrafficAllowed");

  // Pruned enumeration retains best 1-controller and best 2-controller plans.
  std::vector<MemoryStripingPlan> pruned;
  check(enumerateMemoryStripingPlans(memory, 4, pruned, error,
                                     /*pruneDominated=*/true),
        ("enumerate pruned failed: " + error).c_str());
  check(pruned.size() == 2 && pruned[0].planId == "p4_mc_fastx3_mc_slowx1" &&
            pruned[1].planId == "p4_mc_fastx4",
        "pruned preserves exact best multi- and single-controller plans");
  check(pruned[0].effectiveTotalBandwidthBytesPerMs >
            pruned[1].effectiveTotalBandwidthBytesPerMs,
        "multi-controller outperforms saturated single-controller");
  // Exact ordering of all 5 unpruned plans:
  check(allPlans[0].planId == "p4_mc_fastx3_mc_slowx1" &&
            allPlans[1].planId == "p4_mc_fastx2_mc_slowx2" &&
            allPlans[2].planId == "p4_mc_fastx4" &&
            allPlans[3].planId == "p4_mc_fastx1_mc_slowx3" &&
            allPlans[4].planId == "p4_mc_slowx4",
        "exact deterministic ordering across all 5 partitions");
}

void testOversubscriptionBindingsAndMultiplexing() {
  std::string error;

  // 1. Oversubscription decay and minEfficiency clamp exact oracles.
  {
    HardwareMemory clampedMemory("clamp_mem", "dram");
    clampedMemory.setControllers(
        {makeController("mc0", "SP0", 0, 0, 2, 20.0e6, 0.5, 0.4, 0.2)});
    MemoryStripingPlan plan4;
    check(evaluateMemoryStripingPlan(clampedMemory, {4}, plan4, error),
          "4-port oversubscribed plan succeeds");
    // P=4, C=2 -> contention = 1 - 0.4*(2/2) = 0.6 -> eff = 0.6, bw = 12e6.
    checkNear(plan4.controllerLoads[0].efficiency, 0.6, 1e-12,
              "oversubscribed efficiency = 0.6");
    checkNear(plan4.effectiveTotalBandwidthBytesPerMs, 12.0e6, 1e-3,
              "oversubscribed bandwidth = 12e6");
    check(plan4.controllerLoads[0].saturated, "saturated flag set for P > C");

    MemoryStripingPlan plan8;
    check(evaluateMemoryStripingPlan(clampedMemory, {8}, plan8, error),
          "8-port clamped plan succeeds");
    // P=8, C=2 -> 1 - 0.4*(6/2) = -0.2 -> clamped to minEfficiency = 0.2 -> bw = 4e6.
    checkNear(plan8.controllerLoads[0].efficiency, 0.2, 1e-12,
              "minEfficiency clamp = 0.2");
    checkNear(plan8.effectiveTotalBandwidthBytesPerMs, 4.0e6, 1e-3,
              "clamped bandwidth = 4e6");
  }

  // 2. Auxiliary and host-readback controller selection plus channel
  //    multiplexing via requiredBackingChannels().
  {
    HardwareMemory auxMemory("aux_mem", "dram");
    auxMemory.setControllers({
        makeController("low_mc", "SPA", 0, 2, 2, 10.0e6),
        makeController("mid_mc", "SPB", 1, 2, 2, 20.0e6),
        makeController("high_mc", "SPC", 2, 2, 2, 30.0e6),
    });

    // Least-loaded: ports [1, 0, 1] -> mid_mc has 0 assigned ports.
    MemoryStripingPlan plan;
    check(evaluateMemoryStripingPlan(auxMemory, {1, 0, 1}, plan, error),
          "aux least-loaded eval");
    check(plan.auxBinding.has_value() &&
              plan.auxBinding->controllerId == "mid_mc" &&
              plan.auxBinding->bindingTag == "SPB" &&
              plan.auxBinding->bankId == std::optional<uint32_t>(1u),
          "aux selects least-loaded controller mid_mc");

    // Tie on assigned ports (1 vs 1 vs 1) -> highest headroom (high_mc: 30e6).
    check(evaluateMemoryStripingPlan(auxMemory, {1, 1, 1}, plan, error),
          "aux headroom tie-break eval");
    check(plan.auxBinding.has_value() &&
              plan.auxBinding->controllerId == "high_mc" &&
              plan.auxBinding->bindingTag == "SPC" &&
              plan.auxBinding->bankId == std::optional<uint32_t>(2u),
          "aux breaks equal-load tie by highest peak bandwidth headroom");

    // high_mc exhausted (2/2), mid_mc 1/2, low_mc 1/2 -> skips high_mc, picks mid_mc.
    check(evaluateMemoryStripingPlan(auxMemory, {1, 1, 2}, plan, error),
          "aux exhausted skip eval");
    check(plan.auxBinding.has_value() &&
              plan.auxBinding->controllerId == "mid_mc",
          "aux skips exhausted controller high_mc and picks mid_mc");

    // All eligible controllers exhausted (2/2, 2/2, 2/2) -> nullopt.
    check(evaluateMemoryStripingPlan(auxMemory, {2, 2, 2}, plan, error),
          "all exhausted eval succeeds with nullopt aux");
    check(!plan.auxBinding.has_value(),
          "no aux controller selected when every eligible controller is full");

    // All controllers auxTrafficAllowed=false -> nullopt.
    for (MemoryController &controller : auxMemory.getMutableControllers()) {
      controller.auxTrafficAllowed = false;
    }
    check(evaluateMemoryStripingPlan(auxMemory, {1, 0, 0}, plan, error),
          "all disallowed eval succeeds with nullopt aux");
    check(!plan.auxBinding.has_value(),
          "no aux controller selected when all controllers disallow aux");
    check(!plan.hostReadbackBinding.has_value(),
          "no hostReadbackBinding when neither hostCacheable nor aux is free");

    // Host-readback controller selection: prefers least-loaded hostCacheable
    // controller with a free port (even when auxTrafficAllowed=false), falls
    // back to auxBinding when hostCacheable controllers are exhausted.
    HardwareMemory readbackMemory("readback_mem", "dram");
    readbackMemory.setControllers({
        makeController("cache_mc", "SP_CACHE", 0, 2, 2, 16.0e6, 1.0, 0.0, 0.2,
                       /*auxTrafficAllowed=*/false, /*hostCacheable=*/true),
        makeController("bulk_mc", "SP_BULK", 2, 4, 4, 32.0e6, 1.0, 0.0, 0.2,
                       /*auxTrafficAllowed=*/true, /*hostCacheable=*/false),
    });

    check(evaluateMemoryStripingPlan(readbackMemory, {1, 1}, plan, error),
          "host-readback preferred selection eval");
    check(plan.auxBinding.has_value() &&
              plan.auxBinding->controllerId == "bulk_mc" &&
              plan.auxBinding->bindingTag == "SP_BULK" &&
              plan.auxBinding->bankId == std::optional<uint32_t>(2u),
          "auxBinding picks auxTrafficAllowed bulk_mc");
    check(plan.hostReadbackBinding.has_value() &&
              plan.hostReadbackBinding->controllerId == "cache_mc" &&
              plan.hostReadbackBinding->bindingTag == "SP_CACHE" &&
              plan.hostReadbackBinding->bankId == std::optional<uint32_t>(0u),
          "hostReadbackBinding prefers hostCacheable cache_mc with spare port");

    // Exhaust cache_mc (2/2) while bulk_mc has spare ports -> fallback to bulk.
    check(evaluateMemoryStripingPlan(readbackMemory, {2, 1}, plan, error),
          "host-readback exhausted fallback eval");
    check(plan.hostReadbackBinding.has_value() &&
              plan.hostReadbackBinding->controllerId == "bulk_mc",
          "hostReadbackBinding falls back to auxBinding when cacheable is full");

    // Exhaust all controllers (2/2, 4/4) -> both bindings nullopt.
    check(evaluateMemoryStripingPlan(readbackMemory, {2, 4}, plan, error),
          "host-readback all exhausted eval");
    check(!plan.auxBinding.has_value() && !plan.hostReadbackBinding.has_value(),
          "both aux and hostReadbackBinding nullopt when all ports exhausted");

    // Channel multiplexing helper maps 32 logical stream ports via
    // portsPerChannel=8 -> 4 backing physical ports, feeding striping planner.
    HardwareChannel streamChannel("pl_to_array", "streaming", "ddr", "sram");
    streamChannel.setPortsPerChannel(8);
    check(requiredBackingChannels(streamChannel, 0) == 0u &&
              requiredBackingChannels(streamChannel, 1) == 1u &&
              requiredBackingChannels(streamChannel, 8) == 1u &&
              requiredBackingChannels(streamChannel, 9) == 2u &&
              requiredBackingChannels(streamChannel, 32) == 4u &&
              requiredBackingChannels(streamChannel, 33) == 5u,
          "requiredBackingChannels ceiling division");
    HardwareChannel zeroChannel("zero_ch", "streaming", "ddr", "sram");
    zeroChannel.setPortsPerChannel(0);
    check(requiredBackingChannels(zeroChannel, 16) == 0u,
          "requiredBackingChannels returns 0 when portsPerChannel == 0");

    MemoryStripingPlan multiplexedPlan;
    check(planMemoryControllerStriping(
              readbackMemory, requiredBackingChannels(streamChannel, 32),
              multiplexedPlan, error),
          "striping planner consumes channel-multiplexed backing port count");
    check(multiplexedPlan.totalPorts == 4u &&
              multiplexedPlan.planId == "p4_cache_mcx1_bulk_mcx3" &&
              multiplexedPlan.hostReadbackBinding.has_value() &&
              multiplexedPlan.hostReadbackBinding->controllerId == "cache_mc" &&
              multiplexedPlan.auxBinding.has_value() &&
              multiplexedPlan.auxBinding->controllerId == "bulk_mc",
          "4-port multiplexed plan picks 1+3 split with distinct cacheable "
          "readback and bulk aux bindings");

    // Optional bankId (nullopt vs explicit 0 and 2) and bindingTag preservation
    // across JSON parse -> striping planner.
    TargetArchitecture parsedArch;
    const char *kOptionalBankJson = R"json({
      "name": "optional-bank-target",
      "resources": [
        {"id": "host_cpu", "kind": "compute", "capacity": 1}
      ],
      "memories": [
        {
          "id": "dram",
          "kind": "dram",
          "capacity_bytes": 1073741824,
          "alignment_bytes": 64,
          "accessible_resources": ["host_cpu"],
          "controllers": [
            {
              "id": "mc_nobank",
              "reachable_ports": 2,
              "concurrency_channels": 2,
              "bandwidth_bytes_per_ms": 16000000.0,
              "host_cacheable": true
            },
            {
              "id": "mc_bank0",
              "binding_tag": "DRAM_B0",
              "bank_id": 0,
              "reachable_ports": 2,
              "concurrency_channels": 2,
              "bandwidth_bytes_per_ms": 16000000.0
            }
          ]
        }
      ],
      "links": []
    })json";
    auto parsedJson = llvm::json::parse(kOptionalBankJson);
    check(static_cast<bool>(parsedJson), "optional-bank JSON parses");
    check(TargetArchitecture::parseJson(*parsedJson, parsedArch, error),
          ("optional-bank arch parse failed: " + error).c_str());
    const HardwareMemory *parsedDram = parsedArch.findMemory("dram");
    check(parsedDram != nullptr, "parsed dram memory present");
    MemoryStripingPlan optBankPlan;
    check(planMemoryControllerStriping(*parsedDram, 2, optBankPlan, error),
          ("optional-bank striping failed: " + error).c_str());
    check(optBankPlan.portBindings.size() == 2 &&
              optBankPlan.portBindings[0] ==
                  MemoryPortBinding{0, "mc_nobank", "mc_nobank", std::nullopt} &&
              optBankPlan.portBindings[1] ==
                  MemoryPortBinding{1, "mc_bank0", "DRAM_B0", 0u},
          "optional bankId (nullopt and 0) and defaulted bindingTag preserved "
          "in portBindings");
    check(optBankPlan.controllerLoads.size() == 2 &&
              optBankPlan.controllerLoads[0].bindingTag == "mc_nobank" &&
              !optBankPlan.controllerLoads[0].bankId.has_value() &&
              optBankPlan.controllerLoads[1].bindingTag == "DRAM_B0" &&
              optBankPlan.controllerLoads[1].bankId == std::optional<uint32_t>(0u),
          "optional bankId and bindingTag preserved in controllerLoads");
    check(optBankPlan.hostReadbackBinding.has_value() &&
              optBankPlan.hostReadbackBinding->controllerId == "mc_nobank" &&
              optBankPlan.hostReadbackBinding->bindingTag == "mc_nobank" &&
              !optBankPlan.hostReadbackBinding->bankId.has_value(),
          "hostReadbackBinding preserves nullopt bankId and defaulted bindingTag");
  }

  // 3. resolveSupportedPortCounts branches: memory-only, primitive-only, both
  //    empty, disjoint, unsorted/duplicate normalization.
  {
    HardwareMemory memOnly("m1", "dram");
    memOnly.setSupportedPortCounts({4, 2, 4});
    auto resMemOnly = resolveSupportedPortCounts(memOnly, {});
    check(resMemOnly == std::vector<uint32_t>({2, 4}),
          "memory-only sorted deduplicated");

    HardwareMemory emptyMem("m2", "dram");
    auto resPrimOnly = resolveSupportedPortCounts(emptyMem, {8, 2, 8, 0});
    check(resPrimOnly == std::vector<uint32_t>({2, 8}),
          "primitive-only sorted deduplicated and drops zero");
    check(resolveSupportedPortCounts(emptyMem, {}).empty(),
          "both empty returns empty");
    check(resolveSupportedPortCounts(memOnly, {1, 8}).empty(),
          "disjoint lists return empty");
  }
}

void testOrderingBudgetsAndUnboundedPorts() {
  std::string error;

  // 1. Comparator strict weak ordering with 3 near-equal bandwidths separated
  //    by 0.75e-6 and reverse planId order.
  {
    HardwareMemory nearMem("near_mem", "dram");
    nearMem.setControllers({
        makeController("z_slow", "SP0", 0, 1, 1, 10.0e6),
        makeController("m_mid", "SP1", 1, 1, 1, 10.0e6 + 0.75e-6),
        makeController("a_fast", "SP2", 2, 1, 1, 10.0e6 + 1.50e-6),
    });
    std::vector<MemoryStripingPlan> plans;
    check(enumerateMemoryStripingPlans(nearMem, 1, plans, error, false),
          "near-equal bandwidth enumeration succeeds");
    check(plans.size() == 3 && plans[0].planId == "p1_a_fastx1" &&
              plans[1].planId == "p1_m_midx1" &&
              plans[2].planId == "p1_z_slowx1",
          "strict weak ordering ranks exact descending near-equal bandwidths");
  }

  // 2. Equal-bandwidth tie-breaking across all 3 comparator branches
  //    (saturatedControllers, activeControllers, and canonical planId).
  {
    // 2a. Equal bandwidth (8 MiB/ms) with differing saturated counts (0 vs 1)
    //     and opposing lexical planId order ("p2_z_unsatx2" > "p2_a_satx2").
    HardwareMemory saturatedTieMemory("sat_tie_mem", "dram");
    saturatedTieMemory.setControllers({
        makeController("z_unsat", "SP0", 0, 2, 2, 8388608.0),
        makeController("a_sat", "SP1", 1, 2, 1, 8388608.0),
    });
    std::vector<MemoryStripingPlan> saturatedTiePlans;
    check(enumerateMemoryStripingPlans(saturatedTieMemory, 2, saturatedTiePlans,
                                       error, /*pruneDominated=*/false),
          "saturated tie-break enumeration succeeds");
    check(saturatedTiePlans.size() == 3 &&
              saturatedTiePlans[0].planId == "p2_z_unsatx1_a_satx1" &&
              saturatedTiePlans[1].planId == "p2_z_unsatx2" &&
              saturatedTiePlans[2].planId == "p2_a_satx2",
          "equal-bw tie-breaker prefers 0 saturated over 1 saturated despite "
          "opposing lexical planId");
    check(saturatedTiePlans[1].effectiveTotalBandwidthBytesPerMs ==
              saturatedTiePlans[2].effectiveTotalBandwidthBytesPerMs,
          "saturated tie-break candidates have exact equal aggregate bandwidth");

    // 2b. Equal bandwidth (16 MiB/ms) and equal saturated counts (0), differing
    //     activeControllers (1 vs 2), with opposing lexical planId.
    HardwareMemory activeTieMemory("active_tie_mem", "dram");
    activeTieMemory.setControllers({
        makeController("a_half", "SP0", 0, 1, 2, 8388608.0),
        makeController("z_single", "SP1", 1, 2, 2, 16777216.0),
    });
    std::vector<MemoryStripingPlan> activeTiePlans;
    check(enumerateMemoryStripingPlans(activeTieMemory, 2, activeTiePlans,
                                       error, /*pruneDominated=*/false),
          "active-controller tie-break enumeration succeeds");
    check(activeTiePlans.size() == 2 &&
              activeTiePlans[0].planId == "p2_z_singlex2" &&
              activeTiePlans[1].planId == "p2_a_halfx1_z_singlex1",
          "equal-bw equal-saturated tie-breaker prefers fewer active "
          "controllers despite opposing lexical planId");
    check(activeTiePlans[0].effectiveTotalBandwidthBytesPerMs ==
              activeTiePlans[1].effectiveTotalBandwidthBytesPerMs &&
              activeTiePlans[0].activeControllers == 1 &&
              activeTiePlans[1].activeControllers == 2,
          "active tie-break candidates share exact bandwidth with 1 vs 2 "
          "active controllers");

    // 2c. Equal bandwidth, equal saturated (0), equal active (1) -> planId.
    HardwareMemory symMem("sym_mem", "dram");
    symMem.setControllers({
        makeController("mc0", "SP0", 0, 0, 2, 10.0e6),
        makeController("mc1", "SP1", 1, 0, 2, 10.0e6),
    });
    std::vector<MemoryStripingPlan> plans;
    check(enumerateMemoryStripingPlans(symMem, 1, plans, error, false),
          "equal-bw 1-port enumeration");
    check(plans.size() == 2 && plans[0].planId == "p1_mc0x1" &&
              plans[1].planId == "p1_mc1x1",
          "equal-bw tie-breaker falls back to canonical planId");
  }

  // 3. Unbounded port count without any hardcoded 4096 cutoff: 5000 ports on
  //    1 unbounded controller succeeds in both evaluation and enumeration.
  {
    HardwareMemory singleUnbounded("single_unb", "dram");
    singleUnbounded.setControllers(
        {makeController("mc0", "SP0", 0, 0, 2, 10.0e6)});
    std::vector<MemoryStripingPlan> plans;
    check(enumerateMemoryStripingPlans(singleUnbounded, 5000, plans, error),
          "5000 ports accepted on unbounded controller without hardcoded cap");
    check(plans.size() == 1 && plans[0].totalPorts == 5000 &&
              plans[0].portBindings.size() == 5000,
          "5000-port plan and atomic port bindings returned");

    MemoryStripingPlan directEval;
    check(evaluateMemoryStripingPlan(singleUnbounded, {5000}, directEval,
                                     error),
          "direct evaluateMemoryStripingPlan accepts 5000 ports");
    check(directEval.totalPorts == 5000 &&
              directEval.portBindings.size() == 5000,
          "direct 5000-port plan populated");
  }

  // 4. Explicit StripingSearchBudget controls:
  //    4a. Custom tight vs exact partition cap on 3 unbounded controllers with
  //        10 ports -> C(12, 2) = 66 feasible partitions.
  //    4b. Custom tight vs exact DFS expansion cap on 6 controllers x 5 ports
  //        (9331 DFS expansions, 1 feasible leaf), plus relaxed budget unlocking
  //        6 controllers x 6 ports (19608 expansions) that default budget caps.
  //    4c. Zero budget limits rejected fail-closed.
  {
    HardwareMemory threeCtrlMem("budget_part_mem", "dram");
    threeCtrlMem.setControllers({
        makeController("mc0", "SP0", 0, 0, 16, 100.0e6),
        makeController("mc1", "SP1", 1, 0, 16, 10.0e6),
        makeController("mc2", "SP2", 2, 0, 16, 10.0e6),
    });
    std::vector<MemoryStripingPlan> plans;
    expectError(
        enumerateMemoryStripingPlans(threeCtrlMem, 10, plans, error, false,
                                     StripingSearchBudget{16384, 65}),
        error, "search space exceeded budget",
        "tight custom maxEnumeratedPartitions (65 < 66) fails closed");
    check(plans.empty(), "partition budget exhaustion leaves output empty");

    check(enumerateMemoryStripingPlans(threeCtrlMem, 10, plans, error, false,
                                       StripingSearchBudget{16384, 66}),
          "exact custom maxEnumeratedPartitions (66 == 66) succeeds");
    check(plans.size() == 66, "all 66 partitions returned within exact budget");

    // Default budget also fails closed on >4096 partitions (128 ports -> 8385).
    expectError(enumerateMemoryStripingPlans(threeCtrlMem, 128, plans, error),
                error, "search space exceeded budget",
                "default partition budget fails closed on 8385 partitions");

    auto makeUniformConstrainedMemory = [](const char *name,
                                           uint32_t reachablePortsPerCtrl) {
      HardwareMemory constrainedMemory(name, "dram");
      std::vector<MemoryController> controllers;
      controllers.reserve(6);
      for (uint32_t controllerIndex = 0; controllerIndex < 6;
           ++controllerIndex) {
        controllers.push_back(makeController(
            "mc" + std::to_string(controllerIndex),
            "SP" + std::to_string(controllerIndex), controllerIndex,
            reachablePortsPerCtrl, reachablePortsPerCtrl, 10.0e6));
      }
      constrainedMemory.setControllers(std::move(controllers));
      return constrainedMemory;
    };

    // 6x5=30 has 1+6+36+216+1296+7776 = 9331 DFS expansions and 1 leaf.
    HardwareMemory tractableMemory =
        makeUniformConstrainedMemory("dfs_tractable_mem", 5);
    std::vector<MemoryStripingPlan> expansionPlans;
    expectError(
        enumerateMemoryStripingPlans(tractableMemory, 30, expansionPlans, error,
                                     true, StripingSearchBudget{9330, 4096}),
        error, "search space exceeded budget",
        "tight custom maxSearchExpansions (9330 < 9331) fails closed");
    check(enumerateMemoryStripingPlans(tractableMemory, 30, expansionPlans,
                                       error, true,
                                       StripingSearchBudget{9331, 4096}),
          "exact custom maxSearchExpansions (9331 == 9331) succeeds");
    check(expansionPlans.size() == 1 &&
              expansionPlans[0].activeControllers == 6 &&
              expansionPlans[0].totalPorts == 30,
          "tractable 6x5=30 topology returns unique 6-controller plan");

    // 6x6=36 has 19608 DFS expansions: fails under default (16384) budget,
    // succeeds when caller passes explicit budget{20000, 4096} to planner.
    HardwareMemory largerMemory =
        makeUniformConstrainedMemory("dfs_larger_mem", 6);
    MemoryStripingPlan plannedLarger;
    expectError(planMemoryControllerStriping(largerMemory, 36, plannedLarger,
                                             error),
                error, "search space exceeded budget",
                "default expansion budget fails closed on 19608 expansions");
    check(planMemoryControllerStriping(largerMemory, 36, plannedLarger, error,
                                       StripingSearchBudget{20000, 4096}),
          "explicit larger budget unlocks 19608-expansion planning");
    check(plannedLarger.activeControllers == 6 &&
              plannedLarger.totalPorts == 36,
          "explicit budget returned valid 36-port 6-controller plan");

    // Zero budget limits fail closed.
    expectError(
        enumerateMemoryStripingPlans(threeCtrlMem, 2, plans, error, true,
                                     StripingSearchBudget{0, 100}),
        error, "budget limits must be > 0", "zero maxSearchExpansions rejected");
    expectError(
        enumerateMemoryStripingPlans(threeCtrlMem, 2, plans, error, true,
                                     StripingSearchBudget{100, 0}),
        error, "budget limits must be > 0",
        "zero maxEnumeratedPartitions rejected");
  }
}

void testFailClosedControllerRejections() {
  std::string error;
  std::vector<MemoryStripingPlan> plans;
  MemoryStripingPlan eval;

  // 1. No controllers declared.
  expectError(enumerateMemoryStripingPlans(HardwareMemory("empty", "dram"), 2,
                                           plans, error),
              error, "declares no controllers", "empty controllers");

  // 2. Unsupported portCount and exceeding aggregate reachable ports.
  HardwareMemory peakMemory = makeAsymmetricPeakMemory();
  expectError(enumerateMemoryStripingPlans(peakMemory, 0, plans, error), error,
              "portCount must be > 0", "zero port count");
  expectError(enumerateMemoryStripingPlans(peakMemory, 6, plans, error), error,
              "not supported", "unsupported port count");
  {
    HardwareMemory tight = makeAsymmetricPeakMemory();
    tight.getMutableControllers()[0].reachablePorts = 2;
    tight.getMutableControllers()[1].reachablePorts = 2;
    expectError(enumerateMemoryStripingPlans(tight, 8, plans, error), error,
                "exceeds total reachable_ports", "exceeds total reachable");
  }

  // 3. Bad evaluateMemoryStripingPlan inputs, uint32 port-sum overflow, and
  //    aggregate reciprocal bandwidth overflow.
  expectError(evaluateMemoryStripingPlan(peakMemory, {2}, eval, error), error,
              "does not match controller count", "mismatched vector size");
  expectError(evaluateMemoryStripingPlan(peakMemory, {0, 0}, eval, error),
              error, "must be > 0", "zero total ports");
  expectError(evaluateMemoryStripingPlan(peakMemory, {5, 0}, eval, error),
              error, "exceeding reachable_ports", "per-ctrl reachability");
  expectError(evaluateMemoryStripingPlan(peakMemory, {3, 0}, eval, error),
              error, "not in memory supported_port_counts",
              "unsupported eval ports");
  {
    HardwareMemory unboundedTwo("unb_two", "dram");
    unboundedTwo.setControllers({
        makeController("mc0", "SP0", 0, 0, 2, 16.0e6),
        makeController("mc1", "SP1", 1, 0, 2, 16.0e6),
    });
    expectError(evaluateMemoryStripingPlan(
                    unboundedTwo, {std::numeric_limits<uint32_t>::max(), 1u},
                    eval, error),
                error, "overflows uint32_t",
                "total assigned ports uint32_t addition overflow fails closed");
  }

  {
    HardwareMemory overflowMemory("overflow_mem", "dram");
    overflowMemory.setControllers({
        makeController("mc0", "SP0", 0, 2, 1, 1.0e308),
        makeController("mc1", "SP1", 1, 2, 1, 1.0e308),
    });

    MemoryStripingPlan overflowPlan;
    overflowPlan.planId = "stale";
    expectError(evaluateMemoryStripingPlan(overflowMemory, {1, 1}, overflowPlan,
                                           error),
                error, "overflowed finite numeric range",
                "aggregate reciprocal overflow fails closed in evaluation");
    check(overflowPlan.planId.empty() &&
              overflowPlan.effectiveTotalBandwidthBytesPerMs == 0.0,
          "overflow evaluation resets plan output");

    std::vector<MemoryStripingPlan> overflowPlans;
    expectError(
        enumerateMemoryStripingPlans(overflowMemory, 2, overflowPlans, error),
        error, "overflowed finite numeric range",
        "enumeration propagates aggregate overflow failure instead of "
        "dropping assignment or returning Inf");
    check(overflowPlans.empty(),
          "overflow enumeration leaves output vector empty");

    overflowPlan.planId = "stale";
    overflowPlan.totalPorts = 99;
    expectError(
        planMemoryControllerStriping(overflowMemory, 2, overflowPlan, error),
        error, "overflowed finite numeric range",
        "planning propagates aggregate overflow failure");
    check(overflowPlan.planId.empty() && overflowPlan.totalPorts == 0,
          "overflow planning resets plan output");
  }
}

} // namespace

int main() {
  testAsymmetricStripingAndAuxSelection();
  testOversubscriptionBindingsAndMultiplexing();
  testOrderingBudgetsAndUnboundedPorts();
  testFailClosedControllerRejections();
  std::cout << "PASS: memory-controller-model (" << checks << " checks)\n";
  return 0;
}
