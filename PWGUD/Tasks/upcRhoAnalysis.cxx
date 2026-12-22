// Copyright 2019-2020 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.
///
/// \brief  Task for analysis of rho in UPCs using UD tables (from SG producer).
///         Includes event tagging based on ZN information, track selection, reconstruction,
///         and also some basic stuff for decay phi anisotropy studies
/// \author Jakub Juracka, jakub.juracka@cern.ch
/// \file   upcRhoAnalysis.cxx

#include "PWGUD/Core/SGSelector.h"
#include "PWGUD/Core/UPCTauCentralBarrelHelperRL.h"
#include "PWGUD/DataModel/UDTables.h"

#include <CommonConstants/LHCConstants.h>
#include <CommonConstants/MathConstants.h>
#include <CommonConstants/PhysicsConstants.h>
#include <Framework/AnalysisDataModel.h>
#include <Framework/AnalysisHelpers.h>
#include <Framework/AnalysisTask.h>
#include <Framework/Configurable.h>
#include <Framework/HistogramRegistry.h>
#include <Framework/HistogramSpec.h>
#include <Framework/InitContext.h>
#include <Framework/OutputObjHeader.h>
#include <Framework/runDataProcessing.h>

#include <Math/Vector4D.h> // IWYU pragma: keep (do not replace with Math/Vector4Dfwd.h)
#include <Math/Vector4Dfwd.h>
#include <TH1.h>
#include <TH2.h>
#include <TPDGCode.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <random>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace o2;
using namespace o2::framework;
using namespace o2::framework::expressions;

using FullUdSgCollisions = soa::Join<aod::UDCollisions, aod::UDCollisionsSels, aod::UDCollisionSelExtras, aod::UDZdcsReduced, aod::SGCollisions>;
using FullUdDgCollisions = soa::Join<aod::UDCollisions, aod::UDCollisionsSels, aod::UDCollisionSelExtras, aod::UDZdcsReduced>;
using FullUdSgCollisionsWithMcLabels = soa::Join<aod::UDCollisions, aod::UDCollisionsSels, aod::UDCollisionSelExtras, aod::UDZdcsReduced, aod::SGCollisions, aod::UDMcCollsLabels>;
using FullUdTracks = soa::Join<aod::UDTracks, aod::UDTracksExtra, aod::UDTracksDCA, aod::UDTracksPID, aod::UDTracksFlags>;
using FullUdTracksWithMcLabels = soa::Join<aod::UDTracks, aod::UDTracksExtra, aod::UDTracksDCA, aod::UDTracksPID, aod::UDTracksFlags, aod::UDMcTrackLabels>;

namespace o2::aod
{
namespace reco_tree
{
// event info
DECLARE_SOA_COLUMN(RecoSetting, recoSetting, uint16_t);
DECLARE_SOA_COLUMN(RecoRunNumber, recoRunNumber, uint);
DECLARE_SOA_COLUMN(RecoGlobalBC, recoGlobalBC, uint64_t);
DECLARE_SOA_COLUMN(RecoLocalBC, recoLocalBC, uint);
DECLARE_SOA_COLUMN(OccupancyInTime, occupancyInTime, float);
DECLARE_SOA_COLUMN(HadronicRate, hadronicRate, float);
DECLARE_SOA_COLUMN(KNoCollInTimeRangeStandard, kNoCollInTimeRangeStandard, bool);
DECLARE_SOA_COLUMN(KNoCollInRofStandard, kNoCollInRofStandard, bool);
DECLARE_SOA_COLUMN(KNoHighMultCollInPrevRof, kNoHighMultCollInPrevRof, bool);
// vertex info
DECLARE_SOA_COLUMN(RecoPosX, recoPosX, float);
DECLARE_SOA_COLUMN(RecoPosY, recoPosY, float);
DECLARE_SOA_COLUMN(RecoPosZ, recoPosZ, float);
// FIT info
DECLARE_SOA_COLUMN(TotalFT0AmplitudeA, totalFT0AmplitudeA, float);
DECLARE_SOA_COLUMN(TotalFT0AmplitudeC, totalFT0AmplitudeC, float);
DECLARE_SOA_COLUMN(TotalFV0AmplitudeA, totalFV0AmplitudeA, float);
DECLARE_SOA_COLUMN(TotalFDDAmplitudeA, totalFDDAmplitudeA, float);
DECLARE_SOA_COLUMN(TotalFDDAmplitudeC, totalFDDAmplitudeC, float);
DECLARE_SOA_COLUMN(TimeFT0A, timeFT0A, float);
DECLARE_SOA_COLUMN(TimeFT0C, timeFT0C, float);
DECLARE_SOA_COLUMN(TimeFV0A, timeFV0A, float);
DECLARE_SOA_COLUMN(TimeFDDA, timeFDDA, float);
DECLARE_SOA_COLUMN(TimeFDDC, timeFDDC, float);
// ZDC info
DECLARE_SOA_COLUMN(EnergyCommonZNA, energyCommonZNA, float);
DECLARE_SOA_COLUMN(EnergyCommonZNC, energyCommonZNC, float);
DECLARE_SOA_COLUMN(TimeZNA, timeZNA, float);
DECLARE_SOA_COLUMN(TimeZNC, timeZNC, float);
DECLARE_SOA_COLUMN(NeutronClass, neutronClass, int);
// track info
DECLARE_SOA_COLUMN(RecoTrackOneCharge, recoTrackOneCharge, int);
DECLARE_SOA_COLUMN(RecoTrackTwoCharge, recoTrackTwoCharge, int);
DECLARE_SOA_COLUMN(RecoTrackOnePt, recoTrackOnePt, float);
DECLARE_SOA_COLUMN(RecoTrackTwoPt, recoTrackTwoPt, float);
DECLARE_SOA_COLUMN(RecoTrackOneEta, recoTrackOneEta, float);
DECLARE_SOA_COLUMN(RecoTrackTwoEta, recoTrackTwoEta, float);
DECLARE_SOA_COLUMN(RecoTrackOnePhi, recoTrackOnePhi, float);
DECLARE_SOA_COLUMN(RecoTrackTwoPhi, recoTrackTwoPhi, float);
DECLARE_SOA_COLUMN(RecoTrackOneHasTOF, recoTrackOneHasTOF, bool);
DECLARE_SOA_COLUMN(RecoTrackTwoHasTOF, recoTrackTwoHasTOF, bool);
DECLARE_SOA_COLUMN(RecoTrackOnePiPID, recoTrackOnePiPID, float);
DECLARE_SOA_COLUMN(RecoTrackTwoPiPID, recoTrackTwoPiPID, float);
DECLARE_SOA_COLUMN(RecoTrackOneElPID, recoTrackOneElPID, float);
DECLARE_SOA_COLUMN(RecoTrackTwoElPID, recoTrackTwoElPID, float);
DECLARE_SOA_COLUMN(RecoTrackOneKaPID, recoTrackOneKaPID, float);
DECLARE_SOA_COLUMN(RecoTrackTwoKaPID, recoTrackTwoKaPID, float);
DECLARE_SOA_COLUMN(RecoTrackOnePrPID, recoTrackOnePrPID, float);
DECLARE_SOA_COLUMN(RecoTrackTwoPrPID, recoTrackTwoPrPID, float);
// system info
DECLARE_SOA_COLUMN(RecoSystemM, recoSystemM, float);
DECLARE_SOA_COLUMN(RecoSystemPt, recoSystemPt, float);
DECLARE_SOA_COLUMN(RecoSystemY, recoSystemY, float);
DECLARE_SOA_COLUMN(RecoSystemPhi, recoSystemPhi, float);
DECLARE_SOA_COLUMN(RecoDeltaPhiCharge, recoDeltaPhiCharge, float);
DECLARE_SOA_COLUMN(RecoDeltaPhiRandom, recoDeltaPhiRandom, float);
} // namespace reco_tree
DECLARE_SOA_TABLE(RecoTree, "AOD", "RECOTREE",
                  reco_tree::RecoSetting, reco_tree::RecoRunNumber,
                  reco_tree::RecoGlobalBC, reco_tree::RecoLocalBC,
                  reco_tree::OccupancyInTime, reco_tree::HadronicRate,
                  reco_tree::KNoCollInTimeRangeStandard, reco_tree::KNoCollInRofStandard, reco_tree::KNoHighMultCollInPrevRof,
                  reco_tree::RecoPosX, reco_tree::RecoPosY, reco_tree::RecoPosZ,
                  reco_tree::TotalFT0AmplitudeA, reco_tree::TotalFT0AmplitudeC, reco_tree::TotalFV0AmplitudeA, reco_tree::TotalFDDAmplitudeA, reco_tree::TotalFDDAmplitudeC,
                  reco_tree::TimeFT0A, reco_tree::TimeFT0C, reco_tree::TimeFV0A, reco_tree::TimeFDDA, reco_tree::TimeFDDC,
                  reco_tree::EnergyCommonZNA, reco_tree::EnergyCommonZNC, reco_tree::TimeZNA, reco_tree::TimeZNC, reco_tree::NeutronClass,
                  reco_tree::RecoTrackOneCharge, reco_tree::RecoTrackTwoCharge,
                  reco_tree::RecoTrackOnePt, reco_tree::RecoTrackTwoPt,
                  reco_tree::RecoTrackOneEta, reco_tree::RecoTrackTwoEta,
                  reco_tree::RecoTrackOnePhi, reco_tree::RecoTrackTwoPhi,
                  reco_tree::RecoTrackOneHasTOF, reco_tree::RecoTrackTwoHasTOF,
                  reco_tree::RecoTrackOnePiPID, reco_tree::RecoTrackTwoPiPID,
                  reco_tree::RecoTrackOneElPID, reco_tree::RecoTrackTwoElPID,
                  reco_tree::RecoTrackOneKaPID, reco_tree::RecoTrackTwoKaPID,
                  reco_tree::RecoTrackOnePrPID, reco_tree::RecoTrackTwoPrPID,
                  reco_tree::RecoSystemM, reco_tree::RecoSystemPt, reco_tree::RecoSystemY, reco_tree::RecoSystemPhi, reco_tree::RecoDeltaPhiCharge, reco_tree::RecoDeltaPhiRandom);
namespace gen_tree
{
// event info
DECLARE_SOA_COLUMN(GenRunNumber, genRunNumber, int);
DECLARE_SOA_COLUMN(GenGlobalBC, genGlobalBC, uint64_t);
DECLARE_SOA_COLUMN(GenLocalBC, genLocalBC, uint);
// vertex info
DECLARE_SOA_COLUMN(GenPosX, genPosX, float);
DECLARE_SOA_COLUMN(GenPosY, genPosY, float);
DECLARE_SOA_COLUMN(GenPosZ, genPosZ, float);
// track info
DECLARE_SOA_COLUMN(GenTrackOnePDG, genTrackOnePDG, int);
DECLARE_SOA_COLUMN(GenTrackTwoPDG, genTrackTwoPDG, int);
DECLARE_SOA_COLUMN(GenTrackOnePt, genTrackOnePt, float);
DECLARE_SOA_COLUMN(GenTrackTwoPt, genTrackTwoPt, float);
DECLARE_SOA_COLUMN(GenTrackOneEta, genTrackOneEta, float);
DECLARE_SOA_COLUMN(GenTrackTwoEta, genTrackTwoEta, float);
DECLARE_SOA_COLUMN(GenTrackOnePhi, genTrackOnePhi, float);
DECLARE_SOA_COLUMN(GenTrackTwoPhi, genTrackTwoPhi, float);
DECLARE_SOA_COLUMN(GenTrackOneE, genTrackOneE, float);
DECLARE_SOA_COLUMN(GenTrackTwoE, genTrackTwoE, float);
// system info
DECLARE_SOA_COLUMN(GenSystemM, genSystemM, double);
DECLARE_SOA_COLUMN(GenSystemPt, genSystemPt, double);
DECLARE_SOA_COLUMN(GenSystemY, genSystemY, double);
DECLARE_SOA_COLUMN(GenSystemPhi, genSystemPhi, double);
DECLARE_SOA_COLUMN(GenDeltaPhiCharge, genDeltaPhiCharge, double);
DECLARE_SOA_COLUMN(GenDeltaPhiRandom, genDeltaPhiRandom, double);
} // namespace gen_tree
DECLARE_SOA_TABLE(GenTree, "AOD", "GENTREE",
                  gen_tree::GenRunNumber,
                  gen_tree::GenGlobalBC, gen_tree::GenLocalBC,
                  gen_tree::GenPosX, gen_tree::GenPosY, gen_tree::GenPosZ,
                  gen_tree::GenTrackOnePDG, gen_tree::GenTrackTwoPDG,
                  gen_tree::GenTrackOnePt, gen_tree::GenTrackTwoPt,
                  gen_tree::GenTrackOneEta, gen_tree::GenTrackTwoEta,
                  gen_tree::GenTrackOnePhi, gen_tree::GenTrackTwoPhi,
                  gen_tree::GenTrackOneE, gen_tree::GenTrackTwoE,
                  gen_tree::GenSystemM, gen_tree::GenSystemPt, gen_tree::GenSystemY, gen_tree::GenSystemPhi, gen_tree::GenDeltaPhiCharge, gen_tree::GenDeltaPhiRandom);

namespace resolution_tree
{
// reconstruction status
DECLARE_SOA_COLUMN(IsGenInAxE, isGenInAxE, bool);
DECLARE_SOA_COLUMN(IsRecoInAxE, isRecoInAxE, bool);
// gen event info
DECLARE_SOA_COLUMN(GenGlobalBC, genGlobalBC, uint64_t);
DECLARE_SOA_COLUMN(GenLocalBC, genLocalBC, uint);
// gen vertex info
DECLARE_SOA_COLUMN(GenPosX, genPosX, float);
DECLARE_SOA_COLUMN(GenPosY, genPosY, float);
DECLARE_SOA_COLUMN(GenPosZ, genPosZ, float);
// gen track info
DECLARE_SOA_COLUMN(GenTrackOnePDG, genTrackOnePDG, int);
DECLARE_SOA_COLUMN(GenTrackTwoPDG, genTrackTwoPDG, int);
DECLARE_SOA_COLUMN(GenTrackOnePt, genTrackOnePt, float);
DECLARE_SOA_COLUMN(GenTrackTwoPt, genTrackTwoPt, float);
DECLARE_SOA_COLUMN(GenTrackOneEta, genTrackOneEta, float);
DECLARE_SOA_COLUMN(GenTrackTwoEta, genTrackTwoEta, float);
DECLARE_SOA_COLUMN(GenTrackOnePhi, genTrackOnePhi, float);
DECLARE_SOA_COLUMN(GenTrackTwoPhi, genTrackTwoPhi, float);
// gen system info
DECLARE_SOA_COLUMN(GenSystemM, genSystemM, double);
DECLARE_SOA_COLUMN(GenSystemPt, genSystemPt, double);
DECLARE_SOA_COLUMN(GenSystemY, genSystemY, double);
DECLARE_SOA_COLUMN(GenSystemPhi, genSystemPhi, double);
DECLARE_SOA_COLUMN(GenDeltaPhiCharge, genDeltaPhiCharge, double);
DECLARE_SOA_COLUMN(GenDeltaPhiRandom, genDeltaPhiRandom, double);
// reco event info
DECLARE_SOA_COLUMN(RecoRunNumber, recoRunNumber, uint);
DECLARE_SOA_COLUMN(RecoGlobalBC, recoGlobalBC, uint64_t);
DECLARE_SOA_COLUMN(RecoLocalBC, recoLocalBC, uint);
// reco vertex info
DECLARE_SOA_COLUMN(RecoPosX, recoPosX, float);
DECLARE_SOA_COLUMN(RecoPosY, recoPosY, float);
DECLARE_SOA_COLUMN(RecoPosZ, recoPosZ, float);
// reco track info
DECLARE_SOA_COLUMN(RecoTrackOneCharge, recoTrackOneCharge, int);
DECLARE_SOA_COLUMN(RecoTrackTwoCharge, recoTrackTwoCharge, int);
DECLARE_SOA_COLUMN(RecoTrackOnePt, recoTrackOnePt, float);
DECLARE_SOA_COLUMN(RecoTrackTwoPt, recoTrackTwoPt, float);
DECLARE_SOA_COLUMN(RecoTrackOneEta, recoTrackOneEta, float);
DECLARE_SOA_COLUMN(RecoTrackTwoEta, recoTrackTwoEta, float);
DECLARE_SOA_COLUMN(RecoTrackOnePhi, recoTrackOnePhi, float);
DECLARE_SOA_COLUMN(RecoTrackTwoPhi, recoTrackTwoPhi, float);
DECLARE_SOA_COLUMN(RecoTrackOneHasTOF, recoTrackOneHasTOF, bool);
DECLARE_SOA_COLUMN(RecoTrackTwoHasTOF, recoTrackTwoHasTOF, bool);
// reco system info
DECLARE_SOA_COLUMN(RecoSystemM, recoSystemM, float);
DECLARE_SOA_COLUMN(RecoSystemPt, recoSystemPt, float);
DECLARE_SOA_COLUMN(RecoSystemY, recoSystemY, float);
DECLARE_SOA_COLUMN(RecoSystemPhi, recoSystemPhi, float);
DECLARE_SOA_COLUMN(RecoDeltaPhiCharge, recoDeltaPhiCharge, float);
DECLARE_SOA_COLUMN(RecoDeltaPhiRandom, recoDeltaPhiRandom, float);
} // namespace resolution_tree
DECLARE_SOA_TABLE(ResolutionTree, "AOD", "RESOLUTIONTREE",
                  resolution_tree::IsGenInAxE, resolution_tree::IsRecoInAxE,
                  resolution_tree::GenGlobalBC, resolution_tree::GenLocalBC,
                  resolution_tree::GenPosX, resolution_tree::GenPosY, resolution_tree::GenPosZ,
                  resolution_tree::GenTrackOnePDG, resolution_tree::GenTrackTwoPDG,
                  resolution_tree::GenTrackOnePt, resolution_tree::GenTrackTwoPt,
                  resolution_tree::GenTrackOneEta, resolution_tree::GenTrackTwoEta,
                  resolution_tree::GenTrackOnePhi, resolution_tree::GenTrackTwoPhi,
                  resolution_tree::GenSystemM, resolution_tree::GenSystemPt, resolution_tree::GenSystemY, resolution_tree::GenSystemPhi, resolution_tree::GenDeltaPhiCharge, resolution_tree::GenDeltaPhiRandom,
                  resolution_tree::RecoRunNumber, resolution_tree::RecoGlobalBC, resolution_tree::RecoLocalBC,
                  resolution_tree::RecoPosX, resolution_tree::RecoPosY, resolution_tree::RecoPosZ,
                  resolution_tree::RecoTrackOneCharge, resolution_tree::RecoTrackTwoCharge,
                  resolution_tree::RecoTrackOnePt, resolution_tree::RecoTrackTwoPt,
                  resolution_tree::RecoTrackOneEta, resolution_tree::RecoTrackTwoEta,
                  resolution_tree::RecoTrackOnePhi, resolution_tree::RecoTrackTwoPhi,
                  resolution_tree::RecoTrackOneHasTOF, resolution_tree::RecoTrackTwoHasTOF,
                  resolution_tree::RecoSystemM, resolution_tree::RecoSystemPt, resolution_tree::RecoSystemY, resolution_tree::RecoSystemPhi, resolution_tree::RecoDeltaPhiCharge, resolution_tree::RecoDeltaPhiRandom);
} // namespace o2::aod

struct UpcRhoAnalysis {
  Produces<o2::aod::RecoTree> recoTree;
  Produces<o2::aod::GenTree> genTree;
  Produces<o2::aod::ResolutionTree> resolutionTree;

  Preslice<FullUdTracksWithMcLabels> perUdCollision = o2::aod::udtrack::udCollisionId;

  SGSelector sgSelector;

  int nExpectedPions = 2; // only study dipion final states
  std::vector<int> runNumbers = {568336, 568337, 568338};
  AxisSpec runNumberAxis = {static_cast<int>(runNumbers.size()), 0.5, static_cast<double>(runNumbers.size()) + 0.5, "run number"};

  Configurable<bool> cutGapSide{"cutGapSide", true, "apply gap side cut?"};
  Configurable<int> gapSide{"gapSide", 2, "required gap side"};
  Configurable<bool> useTrueGap{"useTrueGap", false, "use true gap?"};
  Configurable<float> cutTrueGapSideFV0{"cutTrueGapSideFV0", 180000, "FV0A threshold for SG selector"};
  Configurable<float> cutTrueGapSideFT0A{"cutTrueGapSideFT0A", 150., "FT0A threshold for SG selector"};
  Configurable<float> cutTrueGapSideFT0C{"cutTrueGapSideFT0C", 50., "FT0C threshold for SG selector"};
  Configurable<float> cutTrueGapSideZDC{"cutTrueGapSideZDC", 10000., "ZDC threshold for SG selector. 0 is <1n, 4.2 is <2n, 6.7 is <3n, 9.5 is <4n, 12.5 is <5n"};

  Configurable<bool> requireTof{"requireTof", false, "require TOF signal?"};
  Configurable<bool> useRecoFlag{"useRecoFlag", false, "use UPC/STD reconstruction flag for event selection?"};
  Configurable<int> cutRecoFlag{"cutRecoFlag", 1, "0 = std mode, 1 = upc mode"};
  Configurable<bool> useRctFlag{"useRctFlag", true, "use RCT flags for event selection?"};
  Configurable<int> cutRctFlag{"cutRctFlag", 4, "0 = off, 1 = CBT, 2 = CBT+ZDC, 3 = CBThadron, 4 = CBThadron+ZDC"};

  Configurable<bool> selectRuns{"selectRuns", false, "select runs?"};
  Configurable<std::vector<int>> selectedRuns{"selectedRuns", {0}, "list of selected runs"};

  Configurable<float> collisionsPosZMaxCut{"collisionsPosZMaxCut", 10.0, "max Z position cut on collisions"};
  Configurable<bool> cutNumContribs{"cutNumContribs", true, "cut on number of contributors?"};
  Configurable<int> collisionsNumContribsMaxCut{"collisionsNumContribsMaxCut", 2, "max number of contributors cut on collisions"};
  Configurable<float> znTimeCut{"znTimeCut", 2.0, "ZN time cut (ns)"};
  Configurable<bool> cutOccupancy{"cutOccupancy", true, "cut on collision occupancy?"};
  Configurable<float> occupancyCut{"occupancyCut", 1000.0, "occupancy cut"};

  Configurable<float> tracksTpcNSigmaPiCut{"tracksTpcNSigmaPiCut", 3.0, "TPC nSigma pion cut"};
  Configurable<bool> rejectLowerProbPairs{"rejectLowerProbPairs", false, "reject track pairs with smaller El/Ka/Pr PID radii?"};
  Configurable<int> tracksMinItsNClsCut{"tracksMinItsNClsCut", 5, "min ITS clusters cut"};
  Configurable<float> tracksMaxItsChi2NClCut{"tracksMaxItsChi2NClCut", 36.0, "max ITS chi2/Ncls cut"};
  Configurable<int> tracksMinTpcNClsFoundCut{"tracksMinTpcNClsFoundCut", 80, "min TPC found clusters cut"};
  Configurable<float> tracksMaxTpcChi2NClCut{"tracksMaxTpcChi2NClCut", 4.0, "max TPC chi2/Ncls cut"};
  Configurable<float> tracksMinPtCut{"tracksMinPtCut", 0.2, "min pT cut on tracks"};
  Configurable<float> tracksEtaCut{"tracksEtaCut", 0.8, "max |eta| cut on tracks"};
  Configurable<bool> applyPid{"applyPid", true, "apply PID before creating derived data?"};
  Configurable<bool> requireTofHits{"requireTofHits", false, "require TOF hits for tracks?"};
  Configurable<int> tracksMinTofHitsCut{"tracksMinTofHitsCut", 1, "min TOF hits cut on tracks"};

  Configurable<float> systemPtCut{"systemPtCut", 0.1, "max pT cut for reco system"};
  Configurable<float> systemYCut{"systemYCut", 0.5, "rapiditiy cut for reco system"};

  ConfigurableAxis mAxis{"mAxis", {400, 0.0, 4.0}, "#it{m} (GeV/#it{c}^{2})"};
  ConfigurableAxis ptAxis{"ptAxis", {100, 0.0, 1.0}, "#it{p}_{T} (GeV/#it{c})"};
  ConfigurableAxis pt2Axis{"pt2Axis", {1000, 0.0, 1.0}, "#it{p}_{T}^{2} (GeV^{2}/#it{c}^{2})"};
  ConfigurableAxis etaAxis{"etaAxis", {300, -1.5, 1.5}, "#it{#eta}"};
  ConfigurableAxis yAxis{"yAxis", {300, -1.5, 1.5}, "#it{y}"};
  ConfigurableAxis phiAxis{"phiAxis", {180, 0.0, o2::constants::math::TwoPI}, "#it{#phi} (rad)"};
  ConfigurableAxis deltaPhiAxis{"deltaPhiAxis", {182, -o2::constants::math::PI, o2::constants::math::PI}, "#Delta#it{#phi} (rad)"};
  ConfigurableAxis znCommonEnergyAxis{"znCommonEnergyAxis", {250, -5.0, 20.0}, "ZN common energy (TeV)"};
  ConfigurableAxis znTimeAxis{"znTimeAxis", {200, -10.0, 10.0}, "ZN time (ns)"};
  ConfigurableAxis nSigmaAxis{"nSigmaAxis", {400, -20.0, 20.0}, "TPC #it{n#sigma}"};
  ConfigurableAxis resolutionAxis{"resolutionAxis", {200, -0.1, 0.1}, "resolution"};
  ConfigurableAxis resolutionAxisWide{"resolutionAxisWide", {1000, -0.5, 0.5}, "resolution wide"};
  ConfigurableAxis localBCAxis{"localBCAxis", {o2::constants::lhc::LHCMaxBunches, -0.5, static_cast<double>(o2::constants::lhc::LHCMaxBunches) - 0.5}, "local BC ID"};

  HistogramRegistry rQC{"rQC", {}, OutputObjHandlingPolicy::AnalysisObject};
  HistogramRegistry rTracks{"rTracks", {}, OutputObjHandlingPolicy::AnalysisObject};
  HistogramRegistry rSystem{"rSystem", {}, OutputObjHandlingPolicy::AnalysisObject};
  HistogramRegistry rMC{"rMC", {}, OutputObjHandlingPolicy::AnalysisObject};
  HistogramRegistry rResolution{"rResolution", {}, OutputObjHandlingPolicy::AnalysisObject};

  void init(o2::framework::InitContext& context)
  {
    if (context.mOptions.get<bool>("processSGdata") || context.mOptions.get<bool>("processDGdata")) {
      // QA
      // collisions
      rQC.add("QC/collisions/all/hLocalBC", "; BC ID; counts", kTH1D, {localBCAxis});
      rQC.add("QC/collisions/all/hPosX", "; vertex #it{x} (cm); counts", kTH1D, {{200, 0.1, 0.1}});
      rQC.add("QC/collisions/all/hPosY", "; vertex #it{y} (cm); counts", kTH1D, {{200, 0.1, 0.1}});
      rQC.add("QC/collisions/all/hPosZ", "; vertex #it{z} (cm); counts", kTH1D, {{400, -20.0, 20.0}});
      rQC.add("QC/collisions/all/hNumContrib", "; number of PV contributors; counts", kTH1D, {{36, -0.5, 35.5}});
      rQC.add("QC/collisions/all/hRctFlag", "; RCT flag; counts", kTH1D, {{5, -0.5, 4.5}});
      rQC.add("QC/collisions/all/hZdcCommonEnergy", "; ZNA common energy (TeV); ZNC common energy (TeV); counts", kTH2D, {znCommonEnergyAxis, znCommonEnergyAxis});
      rQC.add("QC/collisions/all/hZnaCommonEnergyPerRun", "; ZNA common energy (TeV); run number; counts", kTH2D, {znCommonEnergyAxis, runNumberAxis});
      rQC.add("QC/collisions/all/hZncCommonEnergyPerRun", "; ZNC common energy (TeV); run number; counts", kTH2D, {znCommonEnergyAxis, runNumberAxis});
      rQC.add("QC/collisions/all/hZdcTime", "; ZNA time (ns); ZNC time (ns); counts", kTH2D, {znTimeAxis, znTimeAxis});
      rQC.add("QC/collisions/all/hZNTimeVsZNCommonEnergy", "; ZNA/C common energy (TeV); ZNA/C time (ns); counts", kTH2D, {znCommonEnergyAxis, znTimeAxis});
      rQC.add("QC/collisions/all/hTotalFT0AmplitudeA", "; FT0A amplitude; counts", kTH1D, {{160, 0.0, 160.0}});
      rQC.add("QC/collisions/all/hTotalFT0AmplitudeC", "; FT0C amplitude; counts", kTH1D, {{160, 0.0, 160.0}});
      rQC.add("QC/collisions/all/hTotalFV0AmplitudeA", "; FV0A amplitude; counts", kTH1D, {{300, 0.0, 300.0}});
      rQC.add("QC/collisions/all/hTotalFDDAmplitudeA", "; FDDA amplitude; counts", kTH1D, {{160, 0.0, 160.0}});
      rQC.add("QC/collisions/all/hTotalFDDAmplitudeC", "; FDDC amplitude; counts", kTH1D, {{50, 0.0, 50.0}});
      rQC.add("QC/collisions/all/hTimeFT0A", "; FT0A time (ns); counts", kTH1D, {{400, -5.0, 35.0}});
      rQC.add("QC/collisions/all/hTimeFT0C", "; FT0C time (ns); counts", kTH1D, {{400, -5.0, 35.0}});
      rQC.add("QC/collisions/all/hTimeFV0A", "; FV0A time (ns); counts", kTH1D, {{400, -5.0, 35.0}});
      rQC.add("QC/collisions/all/hTimeFDDA", "; FDDA time (ns); counts", kTH1D, {{400, -5.0, 35.0}});
      rQC.add("QC/collisions/all/hTimeFDDC", "; FDDC time (ns); counts", kTH1D, {{400, -5.0, 35.0}});
      rQC.add("QC/collisions/all/hOccupancyInTime", "; occupancy in time; counts", kTH1D, {{1100, 0.0, 1100.0}});
      rQC.add("QC/collisions/all/hRecoMode", "; reconstruction mode; counts", kTH1D, {{2, -0.5, 1.5}});
      rQC.add("QC/collisions/hNumContribVsPVTracks", "; number of track.isPVContributor() per collision; collision.numContrib(); counts", kTH2D, {{101, -0.5, 100.5}, {101, -0.5, 100.5}});
      rQC.add("QC/collisions/all/hkNoCollInTimeRangeStandard", "; kNoCollInTimeRangeStandard; counts", kTH1D, {{2, -0.5, 1.5}});
      rQC.add("QC/collisions/all/hkNoCollInRofStandard", "; kNoCollInRofStandard; counts", kTH1D, {{2, -0.5, 1.5}});
      rQC.add("QC/collisions/all/hkNoHighMultCollInPrevRof", "; kNoHighMultCollInPrevRof; counts", kTH1D, {{2, -0.5, 1.5}});
      // events with selected rho candidates
      rQC.addClone("QC/collisions/all/", "QC/collisions/collisionSelections/");
      rQC.addClone("QC/collisions/all/", "QC/collisions/trackSelections/");
      rQC.addClone("QC/collisions/all/", "QC/collisions/systemSelections/");

      std::vector<std::string> collisionSelectionCounterLabels = {"all collisions", "rapidity gap", "ITS-TPC vertex", "same bunch pile-up", "ITS ROF border", "TF border", "vertex position", "number of contributors", "RCT", "occupancy"};
      rQC.add("QC/collisions/hSelectionCounter", "; ; collisions passing selections", kTH1D, {{static_cast<int>(collisionSelectionCounterLabels.size()), -0.5, static_cast<float>(collisionSelectionCounterLabels.size()) - 0.5}});
      rQC.add("QC/collisions/hSelectionCounterPerRun", "; ; run number; collisions passing selections", kTH2D, {{static_cast<int>(collisionSelectionCounterLabels.size()), -0.5, static_cast<float>(collisionSelectionCounterLabels.size()) - 0.5}, runNumberAxis});
      for (int i = 0; i < static_cast<int>(collisionSelectionCounterLabels.size()); ++i) {
        rQC.get<TH1>(HIST("QC/collisions/hSelectionCounter"))->GetXaxis()->SetBinLabel(i + 1, collisionSelectionCounterLabels[i].c_str());
        rQC.get<TH2>(HIST("QC/collisions/hSelectionCounterPerRun"))->GetXaxis()->SetBinLabel(i + 1, collisionSelectionCounterLabels[i].c_str());
      }
      for (int i = 0; i < static_cast<int>(runNumbers.size()); ++i) {
        rQC.get<TH2>(HIST("QC/collisions/hSelectionCounterPerRun"))->GetYaxis()->SetBinLabel(i + 1, std::to_string(runNumbers[i]).c_str());
      }
      std::vector<std::string> neutronClassLabels = {"0n0n", "Xn0n", "0nXn", "XnXn"};
      rQC.add("QC/collisions/hNeutronClass", "; ; counts", kTH1D, {{4, -0.5, 3.5}});
      for (int i = 0; i < static_cast<int>(neutronClassLabels.size()); ++i) {
        rQC.get<TH1>(HIST("QC/collisions/hNeutronClass"))->GetXaxis()->SetBinLabel(i + 1, neutronClassLabels[i].c_str());
      }
      // tracks
      rQC.add("QC/tracks/all/hTpcNSigmaPi", "; TPC #it{n#sigma}(#pi); counts", kTH1D, {nSigmaAxis});
      rQC.add("QC/tracks/all/hTpcNSigmaEl", "; TPC #it{n#sigma}(e); counts", kTH1D, {nSigmaAxis});
      rQC.add("QC/tracks/all/hTpcNSigmaKa", "; TPC #it{n#sigma}(K); counts", kTH1D, {nSigmaAxis});
      rQC.add("QC/tracks/all/hTpcNSigmaPr", "; TPC #it{n#sigma}(p); counts", kTH1D, {nSigmaAxis});
      rQC.add("QC/tracks/all/hTpcNSigmaMu", "; TPC #it{n#sigma}(#mu); counts", kTH1D, {nSigmaAxis});
      rQC.add("QC/tracks/all/hDcaXYZ", "; track #it{DCA}_{z} (cm); track #it{DCA}_{xy} (cm); counts", kTH2D, {{1000, -5.0, 5.0}, {400, -2.0, 2.0}});
      rQC.add("QC/tracks/all/hItsNCls", "; ITS #it{N}_{cls}; counts", kTH1D, {{9, -0.5, 8.5}});
      rQC.add("QC/tracks/all/hItsChi2NCl", "; ITS #it{#chi}^{2}/#it{N}_{cls}; counts", kTH1D, {{150, 0.0, 15.0}});
      rQC.add("QC/tracks/all/hTpcChi2NCl", "; TPC #it{#chi}^{2}/#it{N}_{cls}; counts", kTH1D, {{150, 0.0, 15.0}});
      rQC.add("QC/tracks/all/hTpcNCls", "; found TPC #it{N}_{cls}; counts", kTH1D, {{160, 0.0, 160.0}}); // tpcNClsFindable() - track.tpcNClsFindableMinusFound
      rQC.add("QC/tracks/all/hTpcNClsCrossedRows", "; TPC crossed rows; counts", kTH1D, {{160, 0.0, 160.0}});
      rQC.add("QC/tracks/all/hTpcNClsCrossedRowsOverNClsFindable", "; TPC crossed rows/findable #it{N}_{cls}; counts", kTH1D, {{160, 0.6, 2.2}});
      rQC.add("QC/tracks/all/hPt", "; #it{p}_{T} (GeV/#it{c}); counts", kTH1D, {ptAxis});
      rQC.add("QC/tracks/all/hEta", "; #it{#eta}; counts", kTH1D, {etaAxis});
      rQC.add("QC/tracks/all/hPhi", "; #it{#phi} (rad); counts", kTH1D, {phiAxis});
      rQC.add("QC/tracks/all/hTpcSignalVsP", "; |#it{p}| (GeV/#it{c}); TPC d#it{E}/d#it{x} signal (arb. units); counts", kTH2D, {ptAxis, {500, 0.0, 500.0}});
      rQC.add("QC/tracks/all/hTpcSignalVsPt", "; #it{p}_{T} (GeV/#it{c}); TPC d#it{E}/d#it{x} signal (arb. units); counts", kTH2D, {ptAxis, {500, 0.0, 500.0}});
      rQC.add("QC/tracks/all/hLength", "; track length (cm); counts", kTH1D, {{1000, 0.0, 1000.0}});
      rQC.add("QC/tracks/all/hTofChi2", "; TOF #it{#chi}^{2}; counts", kTH1D, {{100, 0.0, 10.0}});
      rQC.add("QC/tracks/all/hTofSignalVsP", "; |#it{p}| (GeV/#it{c}); TOF signal (arb. units); counts", kTH2D, {ptAxis, {500, 0.0, 500.0}});
      rQC.add("QC/tracks/all/hTofSignalVsPt", "; #it{p}_{T} (GeV/#it{c}); TOF signal (arb. units); counts", kTH2D, {ptAxis, {500, 0.0, 500.0}});
      rQC.add("QC/tracks/all/hTofExpMom", "; expected momentum from TOF (GeV/#it{c}); counts", kTH1D, {ptAxis});
      rQC.add("QC/tracks/all/hBeta", "; TOF #it{#beta}; counts", kTH1D, {{1000, 0.0, 1.0}});
      rQC.add("QC/tracks/all/hBetaError", "; TOF #it{#beta} error; counts", kTH1D, {{1000, 0.0, 1.0}});
      rQC.add("QC/tracks/all/hTofNSigmaPi", "; TOF #it{n#sigma}(#pi); counts", kTH1D, {nSigmaAxis});
      rQC.add("QC/tracks/all/hTofNSigmaEl", "; TOF #it{n#sigma}(e); counts", kTH1D, {nSigmaAxis});
      rQC.add("QC/tracks/all/hTofNSigmaKa", "; TOF #it{n#sigma}(K); counts", kTH1D, {nSigmaAxis});
      rQC.add("QC/tracks/all/hTofNSigmaPr", "; TOF #it{n#sigma}(p); counts", kTH1D, {nSigmaAxis});
      rQC.add("QC/tracks/all/hTofNSigmaMu", "; TOF #it{n#sigma}(#mu); counts", kTH1D, {nSigmaAxis});
      // tracks passing selections
      rQC.addClone("QC/tracks/all/", "QC/tracks/collisionSelections/");
      rQC.addClone("QC/tracks/all/", "QC/tracks/trackSelections/");
      rQC.addClone("QC/tracks/all/", "QC/tracks/systemSelections/");
      rQC.add("QC/tracks/trackSelections/hRemainingTracks", "; remaining tracks; counts", kTH1D, {{21, -0.5, 20.5}});
      rQC.add("QC/tracks/trackSelections/hTpcNSigmaPi2D", "; TPC #it{n#sigma}(#pi)_{positive}; TPC #it{n#sigma}(#pi)_{negative}; counts", kTH2D, {nSigmaAxis, nSigmaAxis});
      rQC.add("QC/tracks/trackSelections/hTpcNSigmaPi2DAfterCut", "; TPC #it{n#sigma}(#pi)_{positive}; TPC #it{n#sigma}(#pi)_{negative}; counts", kTH2D, {nSigmaAxis, nSigmaAxis});
      rQC.add("QC/tracks/trackSelections/hTpcNSigmaEl2D", "; TPC #it{n#sigma}(e)_{positive}; TPC #it{n#sigma}(e)_{negative}; counts", kTH2D, {nSigmaAxis, nSigmaAxis});
      rQC.add("QC/tracks/trackSelections/hTpcNSigmaKa2D", "; TPC #it{n#sigma}(K)_{positive}; TPC #it{n#sigma}(K)_{negative}; counts", kTH2D, {nSigmaAxis, nSigmaAxis});
      rQC.add("QC/tracks/trackSelections/hTpcNSigmaPr2D", "; TPC #it{n#sigma}(p)_{positive}; TPC #it{n#sigma}(p)_{negative}; counts", kTH2D, {nSigmaAxis, nSigmaAxis});
      rQC.add("QC/tracks/trackSelections/hTpcNSigmaMu2D", "; TPC #it{n#sigma}(#mu)_{positive}; TPC #it{n#sigma}(#mu)_{negative}; counts", kTH2D, {nSigmaAxis, nSigmaAxis});
      // selection counter
      std::vector<std::string> trackSelectionCounterLabels = {"all tracks", "PV contributor", "ITS #it{N}_{cls}", "itsClusterMap check", "ITS #it{#chi}^{2}/#it{N}_{cls}", "TPC #it{#chi}^{2}/#it{N}_{cls}", "TPC found clusters",
                                                              "#it{p}_{T}", "#it{#eta}", "exactly 2 tracks", "PID"};
      rQC.add("QC/tracks/hSelectionCounter", "; ; tracks passing selections", kTH1D, {{static_cast<int>(trackSelectionCounterLabels.size()), -0.5, static_cast<float>(trackSelectionCounterLabels.size()) - 0.5}});
      rQC.add("QC/tracks/hSelectionCounterPerRun", "; ; run number; tracks passing selections", kTH2D, {{static_cast<int>(trackSelectionCounterLabels.size()), -0.5, static_cast<float>(trackSelectionCounterLabels.size()) - 0.5}, runNumberAxis});
      for (int i = 0; i < static_cast<int>(trackSelectionCounterLabels.size()); ++i) {
        rQC.get<TH1>(HIST("QC/tracks/hSelectionCounter"))->GetXaxis()->SetBinLabel(i + 1, trackSelectionCounterLabels[i].c_str());
        rQC.get<TH2>(HIST("QC/tracks/hSelectionCounterPerRun"))->GetXaxis()->SetBinLabel(i + 1, trackSelectionCounterLabels[i].c_str());
      }
      for (int i = 0; i < static_cast<int>(runNumbers.size()); ++i) {
        rQC.get<TH2>(HIST("QC/tracks/hSelectionCounterPerRun"))->GetYaxis()->SetBinLabel(i + 1, std::to_string(runNumbers[i]).c_str());
      }

      rQC.add("QC/tracks/hTofHitCheck", "; positive track TOF hit; negative track TOF hit; counts", kTH2D, {{2, -0.5, 1.5}, {2, -0.5, 1.5}});
      rQC.add("QC/tracks/hTofHitCounter", "; number of tracks with TOF hit; counts", kTH1D, {{3, -0.5, 2.5}});
      // PID "radii" plots
      rQC.add("QC/tracks/hPiPIDRadius", "; #it{n#sigma}(#pi) radius; counts", kTH1D, {{100, 0.0, 10.0}});
      rQC.add("QC/tracks/hElPIDRadius", "; #it{n#sigma}(e) radius; counts", kTH1D, {{100, 0.0, 10.0}});
      rQC.add("QC/tracks/hKaPIDRadius", "; #it{n#sigma}(K) radius; counts", kTH1D, {{100, 0.0, 10.0}});
      rQC.add("QC/tracks/hPrPIDRadius", "; #it{n#sigma}(p) radius; counts", kTH1D, {{100, 0.0, 10.0}});

      // TRACKS (2D)
      rTracks.add("tracks/trackSelections/unlike-sign/hPt", "; #it{p}_{T positive} (GeV/#it{c}); #it{p}_{T negative} (GeV/#it{c}); counts", kTH2D, {ptAxis, ptAxis});
      rTracks.add("tracks/trackSelections/unlike-sign/hEta", "; #it{#eta}_{positive}; #it{#eta}_{negative}; counts", kTH2D, {etaAxis, etaAxis});
      rTracks.add("tracks/trackSelections/unlike-sign/hPhi", "; #it{#phi}_{positive} (rad); #it{#phi}_{negative} (rad); counts", kTH2D, {phiAxis, phiAxis});
      rTracks.addClone("tracks/trackSelections/unlike-sign/", "tracks/trackSelections/like-sign/positive/");
      rTracks.addClone("tracks/trackSelections/unlike-sign/", "tracks/trackSelections/like-sign/negative/");
      rTracks.addClone("tracks/trackSelections/", "tracks/systemSelections/");

      // SYSTEM
      rSystem.add("system/all/unlike-sign/hM", "; #it{m} (GeV/#it{c}^{2}); counts", kTH1D, {mAxis});
      rSystem.add("system/all/unlike-sign/hRecoSettingVsM", "; #it{m} (GeV/#it{c}^{2}); reco setting; counts", kTH2D, {mAxis, {2, -0.5, 1.5}});
      rSystem.add("system/all/unlike-sign/hPt", "; #it{p}_{T} (GeV/#it{c}); counts", kTH1D, {ptAxis});
      rSystem.add("system/all/unlike-sign/hPtReweighting", "; #it{p}_{T} (GeV/#it{c}); counts", kTH1D, {{40, 0.0, 0.2}});
      rSystem.add("system/all/unlike-sign/hPt2", "; #it{p}_{T}^{2} (GeV^{2}/#it{c}^{2}); counts", kTH1D, {pt2Axis});
      rSystem.add("system/all/unlike-sign/hPtVsM", "; #it{m} (GeV/#it{c}^{2}); #it{p}_{T} (GeV/#it{c}); counts", kTH2D, {mAxis, ptAxis});
      rSystem.add("system/all/unlike-sign/hPt2VsM", "; #it{m} (GeV/#it{c}^{2}); #it{p}_{T}^{2} (GeV^{2}/#it{c}^{2}); counts", kTH2D, {mAxis, pt2Axis});
      rSystem.add("system/all/unlike-sign/hY", "; #it{y}; counts", kTH1D, {yAxis});
      rSystem.add("system/all/unlike-sign/hPhi", "; #it{#phi} (rad); counts", kTH1D, {phiAxis});
      rSystem.add("system/all/unlike-sign/hPhiRandom", "; #Delta#it{#phi}_{random} (rad); counts", kTH1D, {deltaPhiAxis});
      rSystem.add("system/all/unlike-sign/hPhiCharge", "; #Delta#it{#phi}_{charge} (rad); counts", kTH1D, {deltaPhiAxis});
      rSystem.add("system/all/unlike-sign/hPhiRandomVsM", "; #it{m} (GeV/#it{c}^{2}); #Delta#it{#phi}_{random} (rad); counts", kTH2D, {mAxis, deltaPhiAxis});
      rSystem.add("system/all/unlike-sign/hPhiChargeVsM", "; #it{m} (GeV/#it{c}^{2}); #Delta#it{#phi}_{charge} (rad); counts", kTH2D, {mAxis, deltaPhiAxis});
      // clones for like-sign
      rSystem.addClone("system/all/unlike-sign/", "system/all/like-sign/positive/");
      rSystem.addClone("system/all/unlike-sign/", "system/all/like-sign/negative/");
      // selected rhos
      rSystem.addClone("system/all/", "system/selected/AnAn/");
      // clones for neutron classes
      rSystem.addClone("system/selected/AnAn/", "system/selected/0n0n/");
      rSystem.addClone("system/selected/AnAn/", "system/selected/Xn0n/");
      rSystem.addClone("system/selected/AnAn/", "system/selected/0nXn/");
      rSystem.addClone("system/selected/AnAn/", "system/selected/XnXn/");
    }

    if (context.mOptions.get<bool>("processMCdata") || context.mOptions.get<bool>("processMCdataWithBCs")) {
      // MC
      // collisions
      rMC.add("MC/collisions/hLocalBC", "; BC ID; counts", kTH1D, {localBCAxis});
      rMC.add("MC/collisions/hPosX", "; vertex #it{x} (cm); counts", kTH1D, {{200, -0.1, 0.1}});
      rMC.add("MC/collisions/hPosY", "; vertex #it{y} (cm); counts", kTH1D, {{200, -0.1, 0.1}});
      rMC.add("MC/collisions/hPosZ", "; vertex #it{z} (cm); counts", kTH1D, {{400, -20.0, 20.0}});
      rMC.add("MC/collisions/hNPions", "; number of pions; counts", kTH1D, {{9, -0.5, 8.5}});
      // tracks
      rMC.add("MC/tracks/all/hPdgCode", "; pdg code; counts", kTH1D, {{2001, -1000.5, 1000.5}});
      rMC.add("MC/tracks/all/hMotherPdgCode", "; mother pdg code; counts", kTH1D, {{2001, -1000.5, 1000.5}});
      rMC.add("MC/tracks/all/hProducedByGenerator", "; produced by generator; counts", kTH1D, {{2, -0.5, 1.5}});
      rMC.add("MC/tracks/all/hIsPhysicalPrimary", "; is physical primary; counts", kTH1D, {{2, -0.5, 1.5}});
      rMC.add("MC/tracks/all/hPt", "; #it{p}_{T} (GeV/#it{c}); counts", kTH1D, {ptAxis});
      rMC.add("MC/tracks/all/hEta", "; #it{#eta}; counts", kTH1D, {etaAxis});
      rMC.add("MC/tracks/all/hPhi", "; #it{#phi} (rad); counts", kTH1D, {phiAxis});
      rMC.add("MC/tracks/all/hE", "; #it{E} (GeV); counts", kTH1D, {{150, 0.0, 1.5}});
      rMC.addClone("MC/tracks/all/", "MC/tracks/primaries/");
      rMC.addClone("MC/tracks/all/", "MC/tracks/prodByGen/");
      // 2D tracks
      rMC.add("MC/tracks/2D/hPt", "; #it{p}_{T positive} (GeV/#it{c}); #it{p}_{T negative} (GeV/#it{c}); counts", kTH2D, {ptAxis, ptAxis});
      rMC.add("MC/tracks/2D/hEta", "; #it{#eta}_{positive}; #it{#eta}_{negative}; counts", kTH2D, {etaAxis, etaAxis});
      rMC.add("MC/tracks/2D/hPhi", "; #it{#phi}_{positive} (rad); #it{#phi}_{negative} (rad); counts", kTH2D, {phiAxis, phiAxis});
      rMC.add("MC/tracks/2D/hE", "; #it{E}_{positive} (GeV); #it{E}_{negative} (GeV); counts", kTH2D, {{150, 0.0, 1.5}, {150, 0.0, 1.5}});
      // system
      rMC.add("MC/system/hM", "; #it{m} (GeV/#it{c}^{2}); counts", kTH1D, {mAxis});
      rMC.add("MC/system/hPt", "; #it{p}_{T} (GeV/#it{c}); counts", kTH1D, {ptAxis});
      rMC.add("MC/system/hPt2", "; #it{p}_{T}^{2} (GeV^{2}/#it{c}^{2}); counts", kTH1D, {pt2Axis});
      rMC.add("MC/system/hPtVsM", "; #it{m} (GeV/#it{c}^{2}); #it{p}_{T} (GeV/#it{c}); counts", kTH2D, {mAxis, ptAxis});
      rMC.add("MC/system/hPt2VsM", "; #it{m} (GeV/#it{c}^{2}); #it{p}_{T}^{2} (GeV^{2}/#it{c}^{2}); counts", kTH2D, {mAxis, pt2Axis});
      rMC.add("MC/system/hY", "; #it{y}; counts", kTH1D, {yAxis});
      rMC.add("MC/system/hPhi", "; #it{#phi} (rad); counts", kTH1D, {phiAxis});
      rMC.add("MC/system/hPhiRandom", "; #Delta#it{#phi}_{random} (rad); counts", kTH1D, {deltaPhiAxis});
      rMC.add("MC/system/hPhiCharge", "; #Delta#it{#phi}_{charge} (rad); counts", kTH1D, {deltaPhiAxis});
      rMC.add("MC/system/hPhiRandomVsM", "; #it{m} (GeV/#it{c}^{2}); #Delta#it{#phi} (rad); counts", kTH2D, {mAxis, deltaPhiAxis});
      rMC.add("MC/system/hPhiChargeVsM", "; #it{m} (GeV/#it{c}^{2}); #Delta#it{#phi} (rad); counts", kTH2D, {mAxis, deltaPhiAxis});
      rMC.add("MC/system/hPhiRandomVsPt", "; #it{p}_{T} (GeV/#it{c}); #Delta#it{#phi} (rad); counts", kTH2D, {ptAxis, deltaPhiAxis});
      rMC.add("MC/system/hPhiChargeVsPt", "; #it{p}_{T} (GeV/#it{c}); #Delta#it{#phi} (rad); counts", kTH2D, {ptAxis, deltaPhiAxis});
      rMC.addClone("MC/system/", "MC/system/selected/");
    }

    if (context.mOptions.get<bool>("processResolution")) {
      // collision matching and vertex resolution
      rResolution.add("MC/resolution/collisions/hMatch", "; McCollision-Collision matched; counts", kTH1D, {{3, -0.5, 2.5}});
      rResolution.add("MC/resolution/collisions/1D/hLocalBC", "; local BC ID_{reco} - local BC ID_{gen}; counts", kTH1D, {{201, -100.5, 100.5}});
      rResolution.add("MC/resolution/collisions/1D/hPosX", "; vertex #it{x}_{reco} - vertex #it{x}_{gen} (cm); counts", kTH1D, {resolutionAxis});
      rResolution.add("MC/resolution/collisions/1D/hPosY", "; vertex #it{y}_{reco} - vertex #it{y}_{gen} (cm); counts", kTH1D, {resolutionAxis});
      rResolution.add("MC/resolution/collisions/1D/hPosZ", "; vertex #it{z}_{reco} - vertex #it{z}_{gen} (cm); counts", kTH1D, {resolutionAxis});
      rResolution.add("MC/resolution/collisions/2D/hLocalBCVsLocalBC", "; local BC ID_{gen}; local BC ID_{reco}; counts", kTH2D, {localBCAxis, localBCAxis});
      rResolution.add("MC/resolution/collisions/2D/hPosXVsPosX", "; vertex #it{x}_{gen} (cm); vertex #it{x}_{reco} (cm); counts", kTH2D, {{200, -0.1, 0.1}, {200, -0.1, 0.1}});
      rResolution.add("MC/resolution/collisions/2D/hPosYVsPosY", "; vertex #it{y}_{gen} (cm); vertex #it{y}_{reco} (cm); counts", kTH2D, {{200, -0.1, 0.1}, {200, -0.1, 0.1}});
      rResolution.add("MC/resolution/collisions/2D/hPosZVsPosZ", "; vertex #it{z}_{gen} (cm); vertex #it{z}_{reco} (cm); counts", kTH2D, {{400, -20.0, 20.0}, {400, -20.0, 20.0}});
      // track matching and resolutions
      rResolution.add("MC/resolution/tracks/1D/hPt", "; 1/#it{p}_{T, reco} - 1/#it{p}_{T, gen} (1/(GeV/#it{c})); counts", kTH1D, {resolutionAxisWide});
      rResolution.add("MC/resolution/tracks/1D/hEta", "; #it{#eta}_{reco} - #it{#eta}_{gen}; counts", kTH1D, {resolutionAxis});
      rResolution.add("MC/resolution/tracks/1D/hPhi", "; #it{#phi}_{reco} - #it{#phi}_{gen} (rad); counts", kTH1D, {resolutionAxis});
      rResolution.add("MC/resolution/tracks/2D/hPtVsPt", "; #it{p}_{T, gen} (GeV/#it{c}); #it{p}_{T, reco} (GeV/#it{c}); counts", kTH2D, {ptAxis, ptAxis});
      rResolution.add("MC/resolution/tracks/2D/hEtaVsEta", "; #it{#eta}_{gen}; #it{#eta}_{reco}; counts", kTH2D, {etaAxis, etaAxis});
      rResolution.add("MC/resolution/tracks/2D/hPhiVsPhi", "; #it{#phi}_{gen} (rad); #it{#phi}_{reco} (rad); counts", kTH2D, {phiAxis, phiAxis});
      // dipion system resolutions (1D and 2D)
      rResolution.add("MC/resolution/system/1D/hM", "; #it{m}_{reco} - #it{m}_{gen} (GeV/#it{c}^{2}); counts", kTH1D, {resolutionAxis});
      rResolution.add("MC/resolution/system/1D/hPt", "; #it{p}_{T, reco} - #it{p}_{T, gen} (GeV/#it{c}); counts", kTH1D, {resolutionAxis});
      rResolution.add("MC/resolution/system/1D/hY", "; #it{y}_{reco} - #it{y}_{gen}; counts", kTH1D, {resolutionAxis});
      rResolution.add("MC/resolution/system/1D/hPhi", "; #it{#phi}_{reco} - #it{#phi}_{gen} (rad); counts", kTH1D, {resolutionAxisWide});
      rResolution.add("MC/resolution/system/1D/hDeltaPhiCharge", "; #Delta#it{#phi}_{charge reco} - #Delta#it{#phi}_{charge gen} (rad); counts", kTH1D, {resolutionAxisWide});
      rResolution.add("MC/resolution/system/1D/hDeltaPhiRandom", "; #Delta#it{#phi}_{random reco} - #Delta#it{#phi}_{random gen} (rad); counts", kTH1D, {resolutionAxisWide});
      rResolution.add("MC/resolution/system/2D/hMVsM", "; #it{m}_{gen} (GeV/#it{c}^{2}); #it{m}_{reco} (GeV/#it{c}^{2}); counts", kTH2D, {mAxis, mAxis});
      rResolution.add("MC/resolution/system/2D/hPtVsPt", "; #it{p}_{T, gen} (GeV/#it{c}); #it{p}_{T, reco} (GeV/#it{c}); counts", kTH2D, {ptAxis, ptAxis});
      rResolution.add("MC/resolution/system/2D/hYVsY", "; #it{y}_{gen}; #it{y}_{reco}; counts", kTH2D, {yAxis, yAxis});
      rResolution.add("MC/resolution/system/2D/hPhiVsPhi", "; #it{#phi}_{gen} (rad); #it{#phi}_{reco} (rad); counts", kTH2D, {phiAxis, phiAxis});
      rResolution.add("MC/resolution/system/2D/hDeltaPhiChargeVsDeltaPhiCharge", "; #Delta#it{#phi}_{charge gen} (rad); #Delta#it{#phi}_{charge reco} (rad); counts", kTH2D, {deltaPhiAxis, deltaPhiAxis});
      rResolution.add("MC/resolution/system/2D/hDeltaPhiRandomVsDeltaPhiRandom", "; #Delta#it{#phi}_{random gen} (rad); #Delta#it{#phi}_{random reco} (rad); counts", kTH2D, {deltaPhiAxis, deltaPhiAxis});
    }
  }

  static constexpr std::array<std::string_view, 4> AppliedSelections = {"all/", "collisionSelections/", "trackSelections/", "systemSelections/"};
  static constexpr std::array<std::string_view, 3> ChargeLabel = {"unlike-sign/", "like-sign/positive/", "like-sign/negative/"};
  static constexpr std::array<std::string_view, 5> NeutronClass = {"AnAn/", "0n0n/", "Xn0n/", "0nXn/", "XnXn/"};

  template <int cuts, typename C>
  void fillCollisionQcHistos(const C& collision, int runIndex) // fills collision QC histograms before/after cuts
  {
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hLocalBC"), collision.globalBC() % o2::constants::lhc::LHCMaxBunches);
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hPosX"), collision.posX());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hPosY"), collision.posY());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hPosZ"), collision.posZ());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hRctFlag"), whichRctFlag(collision));
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hZdcCommonEnergy"), collision.energyCommonZNA(), collision.energyCommonZNC());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hZnaCommonEnergyPerRun"), collision.energyCommonZNA(), runIndex);
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hZncCommonEnergyPerRun"), collision.energyCommonZNC(), runIndex);
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hZdcTime"), collision.timeZNA(), collision.timeZNC());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hZNTimeVsZNCommonEnergy"), collision.energyCommonZNA(), collision.timeZNA());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hZNTimeVsZNCommonEnergy"), collision.energyCommonZNC(), collision.timeZNC());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hNumContrib"), collision.numContrib());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hTotalFT0AmplitudeA"), collision.totalFT0AmplitudeA());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hTotalFT0AmplitudeC"), collision.totalFT0AmplitudeC());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hTotalFV0AmplitudeA"), collision.totalFV0AmplitudeA());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hTotalFDDAmplitudeA"), collision.totalFDDAmplitudeA());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hTotalFDDAmplitudeC"), collision.totalFDDAmplitudeC());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hTimeFT0A"), collision.timeFT0A());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hTimeFT0C"), collision.timeFT0C());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hTimeFV0A"), collision.timeFV0A());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hTimeFDDA"), collision.timeFDDA());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hTimeFDDC"), collision.timeFDDC());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hOccupancyInTime"), collision.occupancyInTime());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hRecoMode"), collision.flags());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hkNoCollInTimeRangeStandard"), collision.trs());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hkNoCollInRofStandard"), collision.trofs());
    rQC.fill(HIST("QC/collisions/") + HIST(AppliedSelections[cuts]) + HIST("hkNoHighMultCollInPrevRof"), collision.hmpr());
  }

  template <int cuts, typename T>
  void fillTrackQcHistos(const T& track)
  {
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hPt"), track.pt());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hEta"), eta(track.px(), track.py(), track.pz()));
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hPhi"), phi(track.px(), track.py()));
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTpcNSigmaPi"), track.tpcNSigmaPi());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTpcNSigmaEl"), track.tpcNSigmaEl());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTpcNSigmaKa"), track.tpcNSigmaKa());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTpcNSigmaPr"), track.tpcNSigmaPr());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTpcNSigmaMu"), track.tpcNSigmaMu());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hDcaXYZ"), track.dcaZ(), track.dcaXY());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hItsNCls"), track.itsNCls());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hItsChi2NCl"), track.itsChi2NCl());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTpcChi2NCl"), track.tpcChi2NCl());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTpcNCls"), (getTpcNClsFound(track.tpcNClsFindable(), track.tpcNClsFindableMinusFound())));
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTpcNClsCrossedRows"), track.tpcNClsCrossedRows());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTpcNClsCrossedRowsOverNClsFindable"), (static_cast<double>(track.tpcNClsCrossedRows()) / static_cast<double>(track.tpcNClsFindable())));
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTpcSignalVsP"), std::abs(momentum(track.px(), track.py(), track.pz())), track.tpcSignal());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTpcSignalVsPt"), track.pt(), track.tpcSignal());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hLength"), track.length());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTofChi2"), track.tofChi2());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTofSignalVsP"), std::abs(momentum(track.px(), track.py(), track.pz())), track.tofSignal());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTofSignalVsPt"), track.pt(), track.tofSignal());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTofExpMom"), track.tofExpMom());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hBeta"), track.beta());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hBetaError"), track.betaerror());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTofNSigmaPi"), track.tofNSigmaPi());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTofNSigmaEl"), track.tofNSigmaEl());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTofNSigmaKa"), track.tofNSigmaKa());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTofNSigmaPr"), track.tofNSigmaPr());
    rQC.fill(HIST("QC/tracks/") + HIST(AppliedSelections[cuts]) + HIST("hTofNSigmaMu"), track.tofNSigmaMu());
  }

  template <int cuts, int charge>
  void fillTrack2dHistos(float positivePt, float negativePt, float positiveEta, float negativeEta, float positivePhi, float negativePhi)
  {
    rTracks.fill(HIST("tracks/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hPt"), positivePt, negativePt);
    rTracks.fill(HIST("tracks/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hEta"), positiveEta, negativeEta);
    rTracks.fill(HIST("tracks/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hPhi"), positivePhi, negativePhi);
  }

  template <int cuts, int neutronClass, int charge>
  void fillSystemHistos(float mass, float pt, float rapidity, float phi, float phiRandom, float phiCharge)
  {
    if (cuts == 0) {
      rSystem.fill(HIST("system/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hM"), mass);
      rSystem.fill(HIST("system/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hPt"), pt);
      rSystem.fill(HIST("system/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hPtReweighting"), pt);
      rSystem.fill(HIST("system/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hPt2"), pt * pt);
      rSystem.fill(HIST("system/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hPtVsM"), mass, pt);
      rSystem.fill(HIST("system/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hPt2VsM"), mass, pt * pt);
      rSystem.fill(HIST("system/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hY"), rapidity);
      rSystem.fill(HIST("system/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hPhi"), phi);
      rSystem.fill(HIST("system/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hPhiRandom"), phiRandom);
      rSystem.fill(HIST("system/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hPhiCharge"), phiCharge);
      rSystem.fill(HIST("system/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hPhiRandomVsM"), mass, phiRandom);
      rSystem.fill(HIST("system/") + HIST(AppliedSelections[cuts]) + HIST(ChargeLabel[charge]) + HIST("hPhiChargeVsM"), mass, phiCharge);
    } else {
      rSystem.fill(HIST("system/") + HIST("selected/") + HIST(NeutronClass[neutronClass]) + HIST(ChargeLabel[charge]) + HIST("hM"), mass);
      rSystem.fill(HIST("system/") + HIST("selected/") + HIST(NeutronClass[neutronClass]) + HIST(ChargeLabel[charge]) + HIST("hPt"), pt);
      rSystem.fill(HIST("system/") + HIST("selected/") + HIST(NeutronClass[neutronClass]) + HIST(ChargeLabel[charge]) + HIST("hPtReweighting"), pt);
      rSystem.fill(HIST("system/") + HIST("selected/") + HIST(NeutronClass[neutronClass]) + HIST(ChargeLabel[charge]) + HIST("hPt2"), pt * pt);
      rSystem.fill(HIST("system/") + HIST("selected/") + HIST(NeutronClass[neutronClass]) + HIST(ChargeLabel[charge]) + HIST("hPtVsM"), mass, pt);
      rSystem.fill(HIST("system/") + HIST("selected/") + HIST(NeutronClass[neutronClass]) + HIST(ChargeLabel[charge]) + HIST("hPt2VsM"), mass, pt * pt);
      rSystem.fill(HIST("system/") + HIST("selected/") + HIST(NeutronClass[neutronClass]) + HIST(ChargeLabel[charge]) + HIST("hY"), rapidity);
      rSystem.fill(HIST("system/") + HIST("selected/") + HIST(NeutronClass[neutronClass]) + HIST(ChargeLabel[charge]) + HIST("hPhi"), phi);
      rSystem.fill(HIST("system/") + HIST("selected/") + HIST(NeutronClass[neutronClass]) + HIST(ChargeLabel[charge]) + HIST("hPhiRandom"), phiRandom);
      rSystem.fill(HIST("system/") + HIST("selected/") + HIST(NeutronClass[neutronClass]) + HIST(ChargeLabel[charge]) + HIST("hPhiCharge"), phiCharge);
      rSystem.fill(HIST("system/") + HIST("selected/") + HIST(NeutronClass[neutronClass]) + HIST(ChargeLabel[charge]) + HIST("hPhiRandomVsM"), mass, phiRandom);
      rSystem.fill(HIST("system/") + HIST("selected/") + HIST(NeutronClass[neutronClass]) + HIST(ChargeLabel[charge]) + HIST("hPhiChargeVsM"), mass, phiCharge);
    }
  }

  bool cutItsLayers(uint8_t itsClusterMap) const
  {
    std::vector<std::pair<int8_t, std::array<uint8_t, 3>>> requiredITSHits{};
    requiredITSHits.push_back(std::make_pair(1, std::array<uint8_t, 3>{0, 1, 2})); // at least one hit in the inner barrel
    constexpr uint8_t KnBit = 1;
    for (const auto& itsRequirement : requiredITSHits) {
      auto hits = std::count_if(itsRequirement.second.begin(), itsRequirement.second.end(), [&](auto&& requiredLayer) { return itsClusterMap & (KnBit << requiredLayer); });

      if ((itsRequirement.first == -1) && (hits > 0)) {
        return false; // no hits were required in specified layers
      }
      if (hits < itsRequirement.first) {
        return false; // not enough hits found in specified layers
      }
    }
    return true;
  }

  template <typename C>
  int whichRctFlag(const C& collision)
  {
    // check from the most strict to the least strict
    if (sgSelector.isCBTHadronZdcOk(collision)) {
      return 4;
    }
    if (sgSelector.isCBTHadronOk(collision)) {
      return 3;
    }
    if (sgSelector.isCBTZdcOk(collision)) {
      return 2;
    }
    if (sgSelector.isCBTOk(collision)) {
      return 1;
    }
    return 0;
  }

  template <typename C>
  bool isGoodRctFlag(const C& collision)
  {
    switch (cutRctFlag) {
      case 1:
        return sgSelector.isCBTOk(collision);
      case 2:
        return sgSelector.isCBTZdcOk(collision);
      case 3:
        return sgSelector.isCBTHadronOk(collision);
      case 4:
        return sgSelector.isCBTHadronZdcOk(collision);
      default:
        return true;
    }
  }

  template <typename C>
  bool collisionPassesCuts(const C& collision, int runIndex) // collision cuts
  {
    if (!collision.vtxITSTPC()) {
      return false;
    }
    rQC.fill(HIST("QC/collisions/hSelectionCounter"), 2);
    rQC.fill(HIST("QC/collisions/hSelectionCounterPerRun"), 2, runIndex);

    if (!collision.sbp()) {
      return false;
    }
    rQC.fill(HIST("QC/collisions/hSelectionCounter"), 3);
    rQC.fill(HIST("QC/collisions/hSelectionCounterPerRun"), 3, runIndex);

    if (!collision.itsROFb()) {
      return false;
    }
    rQC.fill(HIST("QC/collisions/hSelectionCounter"), 4);
    rQC.fill(HIST("QC/collisions/hSelectionCounterPerRun"), 4, runIndex);

    if (!collision.tfb()) {
      return false;
    }
    rQC.fill(HIST("QC/collisions/hSelectionCounter"), 5);
    rQC.fill(HIST("QC/collisions/hSelectionCounterPerRun"), 5, runIndex);

    if (std::abs(collision.posZ()) >= collisionsPosZMaxCut) {
      return false;
    }
    rQC.fill(HIST("QC/collisions/hSelectionCounter"), 6);
    rQC.fill(HIST("QC/collisions/hSelectionCounterPerRun"), 6, runIndex);

    if (cutNumContribs) {
      if (collision.numContrib() > collisionsNumContribsMaxCut) {
        return false;
      }
      rQC.fill(HIST("QC/collisions/hSelectionCounter"), 7);
      rQC.fill(HIST("QC/collisions/hSelectionCounterPerRun"), 7, runIndex);
    }

    if (useRctFlag) {
      if (!isGoodRctFlag(collision)) { // check RCT flags
        return false;
      }
      rQC.fill(HIST("QC/collisions/hSelectionCounter"), 8);
      rQC.fill(HIST("QC/collisions/hSelectionCounterPerRun"), 8, runIndex);
    }

    if (cutOccupancy) {
      if (collision.occupancyInTime() >= occupancyCut) {
        return false;
      }
      rQC.fill(HIST("QC/collisions/hSelectionCounter"), 9);
      rQC.fill(HIST("QC/collisions/hSelectionCounterPerRun"), 9, runIndex);
    }

    // if all selections passed
    return true;
  }

  uint16_t getTpcNClsFound(uint8_t tpcNClsFindable, int8_t tpcNClsFindableMinusFound)
  {
    uint16_t res = tpcNClsFindable;
    if (tpcNClsFindable <= tpcNClsFindableMinusFound) {
      res += 256;
    }
    return res - tpcNClsFindableMinusFound;
  }

  template <typename T>
  bool trackPassesCuts(const T& track, int runIndex, int& tofHitCounter) // track cuts (PID done separately)
  {
    rQC.fill(HIST("QC/tracks/hSelectionCounter"), 0);
    rQC.fill(HIST("QC/tracks/hSelectionCounterPerRun"), 0, runIndex);

    if (!track.isPVContributor()) {
      return false;
    }
    rQC.fill(HIST("QC/tracks/hSelectionCounter"), 1);
    rQC.fill(HIST("QC/tracks/hSelectionCounterPerRun"), 1, runIndex);

    if (track.itsNCls() < tracksMinItsNClsCut) {
      return false;
    }
    rQC.fill(HIST("QC/tracks/hSelectionCounter"), 2);
    rQC.fill(HIST("QC/tracks/hSelectionCounterPerRun"), 2, runIndex);

    if (!cutItsLayers(track.itsClusterMap())) {
      return false;
    }
    rQC.fill(HIST("QC/tracks/hSelectionCounter"), 3);
    rQC.fill(HIST("QC/tracks/hSelectionCounterPerRun"), 3, runIndex);

    if (track.itsChi2NCl() >= tracksMaxItsChi2NClCut) {
      return false;
    }
    rQC.fill(HIST("QC/tracks/hSelectionCounter"), 4);
    rQC.fill(HIST("QC/tracks/hSelectionCounterPerRun"), 4, runIndex);

    if (track.tpcChi2NCl() >= tracksMaxTpcChi2NClCut) {
      return false;
    }
    rQC.fill(HIST("QC/tracks/hSelectionCounter"), 5);
    rQC.fill(HIST("QC/tracks/hSelectionCounterPerRun"), 5, runIndex);

    if (getTpcNClsFound(track.tpcNClsFindable(), track.tpcNClsFindableMinusFound()) < tracksMinTpcNClsFoundCut) {
      return false;
    }
    rQC.fill(HIST("QC/tracks/hSelectionCounter"), 6);
    rQC.fill(HIST("QC/tracks/hSelectionCounterPerRun"), 6, runIndex);

    if (track.pt() <= tracksMinPtCut) {
      return false;
    }
    rQC.fill(HIST("QC/tracks/hSelectionCounter"), 7);
    rQC.fill(HIST("QC/tracks/hSelectionCounterPerRun"), 7, runIndex);

    if (std::abs(eta(track.px(), track.py(), track.pz())) >= tracksEtaCut) {
      return false;
    }
    rQC.fill(HIST("QC/tracks/hSelectionCounter"), 8);
    rQC.fill(HIST("QC/tracks/hSelectionCounterPerRun"), 8, runIndex);

    // if track has a TOF hit, increment the counter
    if (track.hasTOF()) {
      tofHitCounter++;
    }

    // if all selections passed
    return true;
  }

  template <typename T>
  bool tracksPassPID(const T& cutTracks) // n-dimensional pion PID cut
  {
    float radiusPi = 0.0, radiusEl = 0.0, radiusKa = 0.0, radiusPr = 0.0;
    for (const auto& track : cutTracks) {
      radiusEl += std::pow(track.tpcNSigmaEl(), 2);
      radiusKa += std::pow(track.tpcNSigmaKa(), 2);
      radiusPi += std::pow(track.tpcNSigmaPi(), 2);
      radiusPr += std::pow(track.tpcNSigmaPr(), 2);
    }
    rQC.fill(HIST("QC/tracks/hPiPIDRadius"), std::sqrt(radiusPi));
    rQC.fill(HIST("QC/tracks/hElPIDRadius"), std::sqrt(radiusEl));
    rQC.fill(HIST("QC/tracks/hKaPIDRadius"), std::sqrt(radiusKa));
    rQC.fill(HIST("QC/tracks/hPrPIDRadius"), std::sqrt(radiusPr));
    if (rejectLowerProbPairs) {
      return ((radiusPi < std::pow(tracksTpcNSigmaPiCut, 2)) && (radiusPi < radiusEl) && (radiusPi < radiusKa) && (radiusPi < radiusPr));
    }
    return radiusPi < std::pow(tracksTpcNSigmaPiCut, 2);
  }

  template <typename T>
  int tracksTotalCharge(const T& cutTracks) // total charge of selected tracks
  {
    int charge = 0;
    for (const auto& track : cutTracks) {
      charge += track.sign();
    }
    return charge;
  }

  template <typename T>
  int tracksTotalChargeMC(const T& cutTracks) // total charge of selected MC tracks
  {
    int charge = 0;
    for (const auto& track : cutTracks) {
      charge += track.pdgCode() / std::abs(track.pdgCode());
    }
    return charge;
  }

  bool systemPassesCuts(const ROOT::Math::PxPyPzMVector& system) // system cuts
  {
    if (system.Pt() >= systemPtCut) {
      return false;
    }
    if (std::abs(system.Rapidity()) >= systemYCut) {
      return false;
    }
    return true;
  }

  ROOT::Math::PxPyPzMVector reconstructSystem(const std::vector<ROOT::Math::PxPyPzMVector>& cutTracksLVs) // reconstruct system from 4-vectors
  {
    ROOT::Math::PxPyPzMVector system;
    for (const auto& trackLV : cutTracksLVs) {
      system += trackLV;
    }
    return system;
  }

  float getDeltaPhi(const std::vector<ROOT::Math::PxPyPzMVector>& cutTracksLVs, const bool doRandom = false)
  {
    std::array<int, 2> indices = {0, 1}; // by default the tracks are ordered with positive first

    // if desired, shuffle the indices to randomize the order of the tracks
    if (doRandom) {
      unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
      std::shuffle(std::begin(indices), std::end(indices), std::default_random_engine(seed));
    }

    // calculate delta phi
    const auto& p1 = cutTracksLVs[indices[0]];
    const auto& p2 = cutTracksLVs[indices[1]];
    ROOT::Math::PxPyPzMVector pPlus = p1 + p2, pMinus = p1 - p2;
    double deltaPhi = pPlus.Phi() - pMinus.Phi();

    // ensure delta phi is in the range [-pi, pi)
    while (deltaPhi >= o2::constants::math::PI) {
      deltaPhi -= o2::constants::math::TwoPI;
    }
    while (deltaPhi < -o2::constants::math::PI) {
      deltaPhi += o2::constants::math::TwoPI;
    }

    return deltaPhi;
  }

  // function to obtain index of run from the run number vector
  // search for passed run number in the vector and return its index +1 to use in the filling of a histogram
  int getRunIndex(int runNumber, const std::vector<int>& runNumberList)
  {
    auto it = std::find(runNumberList.begin(), runNumberList.end(), runNumber);
    if (it != runNumberList.end()) {
      return std::distance(runNumberList.begin(), it) + 1; // +1 to avoid 0 bin in histogram
    }
    return 0; // return 0 if run number not found
  }

  template <typename C, typename T>
  void processReco(C const& collision, T const& tracks, const int runIndex)
  {
    // check if the collision run number is contained within the selectedRuns vector
    if (selectRuns && getRunIndex(collision.runNumber(), selectedRuns) == 0) {
      return;
    }

    // check the number of PV tracks and the number of PV contrubutors
    int nPVTracks = 0;
    for (const auto& track : tracks) {
      if (track.isPVContributor()) {
        nPVTracks++;
      }
      fillTrackQcHistos<0>(track); // fill QC histograms before cuts
    }
    rQC.fill(HIST("QC/collisions/hNumContribVsPVTracks"), nPVTracks, collision.numContrib());

    fillCollisionQcHistos<0>(collision, runIndex);   // fill QC histograms before cuts
    if (!collisionPassesCuts(collision, runIndex)) { // apply collision cuts
      return;
    }
    fillCollisionQcHistos<1>(collision, runIndex); // fill QC histograms after cuts

    int neutronClass = -1;
    bool xnxn = false, onon = false, xnon = false, onxn = false;
    float energyCommonZNA = collision.energyCommonZNA(), energyCommonZNC = collision.energyCommonZNC();
    float timeZNA = collision.timeZNA(), timeZNC = collision.timeZNC();
    if (std::isinf(energyCommonZNA)) {
      energyCommonZNA = -999;
    }
    if (std::isinf(energyCommonZNC)) {
      energyCommonZNC = -999;
    }
    if (std::isinf(timeZNA)) {
      timeZNA = -999;
    }
    if (std::isinf(timeZNC)) {
      timeZNC = -999;
    }

    if (std::abs(timeZNA) >= znTimeCut && std::abs(timeZNC) >= znTimeCut) {
      onon = true;
      neutronClass = 0;
    }
    if (std::abs(timeZNA) < znTimeCut && std::abs(timeZNC) >= znTimeCut) {
      xnon = true;
      neutronClass = 1;
    }
    if (std::abs(timeZNA) >= znTimeCut && std::abs(timeZNC) < znTimeCut) {
      onxn = true;
      neutronClass = 2;
    }
    if (std::abs(timeZNA) < znTimeCut && std::abs(timeZNC) < znTimeCut) {
      xnxn = true;
      neutronClass = 3;
    }
    rQC.fill(HIST("QC/collisions/hNeutronClass"), neutronClass);

    std::vector<decltype(tracks.begin())> cutTracks; // store selected tracks
    cutTracks.reserve(tracks.size());
    int tofHitCounter = 0; // counter for tracks with TOF hits
    for (const auto& track : tracks) {
      fillTrackQcHistos<1>(track); // fill QC histograms before cuts

      if (!trackPassesCuts(track, runIndex, tofHitCounter)) { // apply track cuts
        continue;
      }
      cutTracks.push_back(track);
    }
    rQC.fill(HIST("QC/tracks/trackSelections/hRemainingTracks"), cutTracks.size());

    if (static_cast<int>(cutTracks.size()) != nExpectedPions) { // further consider only two pion systems
      return;
    }
    for (int i = 0; i < nExpectedPions; i++) {
      rQC.fill(HIST("QC/tracks/hSelectionCounter"), 9);
      rQC.fill(HIST("QC/tracks/hSelectionCounterPerRun"), 9, runIndex);
    }

    rQC.fill(HIST("QC/tracks/hTofHitCounter"), tofHitCounter);
    if (requireTofHits && tofHitCounter < tracksMinTofHitsCut) { // require at least one track with TOF hit
      return;
    }

    // create a vector of 4-vectors for selected tracks
    std::vector<ROOT::Math::PxPyPzMVector> cutTracksLVs;
    cutTracksLVs.reserve(cutTracks.size());
    for (const auto& cutTrack : cutTracks) {
      cutTracksLVs.push_back(ROOT::Math::PxPyPzMVector(cutTrack.px(), cutTrack.py(), cutTrack.pz(), o2::constants::physics::MassPionCharged)); // apriori assume pion mass
    }

    // swap tracks if the first has negative charge (if tracks are same-charged, the ordering is arbitrary)
    if (tracksTotalCharge(cutTracks) == 0 && cutTracks[0].sign() < 0) {
      std::swap(cutTracks[0], cutTracks[1]);
      std::swap(cutTracksLVs[0], cutTracksLVs[1]);
    }

    rQC.fill(HIST("QC/tracks/trackSelections/hTpcNSigmaPi2D"), cutTracks[0].tpcNSigmaPi(), cutTracks[1].tpcNSigmaPi());
    rQC.fill(HIST("QC/tracks/trackSelections/hTpcNSigmaEl2D"), cutTracks[0].tpcNSigmaEl(), cutTracks[1].tpcNSigmaEl());
    rQC.fill(HIST("QC/tracks/trackSelections/hTpcNSigmaKa2D"), cutTracks[0].tpcNSigmaKa(), cutTracks[1].tpcNSigmaKa());
    rQC.fill(HIST("QC/tracks/trackSelections/hTpcNSigmaPr2D"), cutTracks[0].tpcNSigmaPr(), cutTracks[1].tpcNSigmaPr());
    rQC.fill(HIST("QC/tracks/trackSelections/hTpcNSigmaMu2D"), cutTracks[0].tpcNSigmaMu(), cutTracks[1].tpcNSigmaMu());

    float positivePt = pt(cutTracks[0].px(), cutTracks[0].py());
    float negativePt = pt(cutTracks[1].px(), cutTracks[1].py());
    float positiveEta = eta(cutTracks[0].px(), cutTracks[0].py(), cutTracks[0].pz());
    float negativeEta = eta(cutTracks[1].px(), cutTracks[1].py(), cutTracks[1].pz());
    float positivePhi = phi(cutTracks[0].px(), cutTracks[0].py());
    float negativePhi = phi(cutTracks[1].px(), cutTracks[1].py());
    float phiCharge = getDeltaPhi(cutTracksLVs);
    float phiRandom = getDeltaPhi(cutTracksLVs, true);

    if (applyPid && !tracksPassPID(cutTracks)) { // apply PID cut before creating derived data if desired
      return;
    }

    ROOT::Math::PxPyPzMVector system = reconstructSystem(cutTracksLVs);
    int totalCharge = tracksTotalCharge(cutTracks);
    float mass = system.M();
    float pT = system.Pt();
    float rapidity = system.Rapidity();
    float systemPhi = system.Phi() + o2::constants::math::PI;

    // fill recoTree
    recoTree(collision.flags(), collision.runNumber(),
             collision.globalBC(), collision.globalBC() % o2::constants::lhc::LHCMaxBunches,
             collision.occupancyInTime(), collision.hadronicRate(),
             collision.trs(), collision.trofs(), collision.hmpr(),
             collision.posX(), collision.posY(), collision.posZ(),
             collision.totalFT0AmplitudeA(), collision.totalFT0AmplitudeC(), collision.totalFV0AmplitudeA(), collision.totalFDDAmplitudeA(), collision.totalFDDAmplitudeC(),
             collision.timeFT0A(), collision.timeFT0C(), collision.timeFV0A(), collision.timeFDDA(), collision.timeFDDC(),
             energyCommonZNA, energyCommonZNC, timeZNA, timeZNC, neutronClass,
             cutTracks[0].sign(), cutTracks[1].sign(),
             positivePt, negativePt,
             positiveEta, negativeEta,
             positivePhi, negativePhi,
             cutTracks[0].hasTOF(), cutTracks[1].hasTOF(),
             cutTracks[0].tpcNSigmaPi(), cutTracks[1].tpcNSigmaPi(),
             cutTracks[0].tpcNSigmaEl(), cutTracks[1].tpcNSigmaEl(),
             cutTracks[0].tpcNSigmaKa(), cutTracks[1].tpcNSigmaKa(),
             cutTracks[0].tpcNSigmaPr(), cutTracks[1].tpcNSigmaPr(),
             mass, pT, rapidity, systemPhi, phiCharge, phiRandom);

    if (!tracksPassPID(cutTracks)) { // apply PID cut
      return;
    }
    rQC.fill(HIST("QC/tracks/trackSelections/hTpcNSigmaPi2DAfterCut"), cutTracks[0].tpcNSigmaPi(), cutTracks[1].tpcNSigmaPi());

    for (const auto& cutTrack : cutTracks) {
      rQC.fill(HIST("QC/tracks/hSelectionCounter"), 10);
      rQC.fill(HIST("QC/tracks/hSelectionCounterPerRun"), 10, runIndex);
      fillTrackQcHistos<2>(cutTrack); // fill QC histograms after cuts
    }
    rQC.fill(HIST("QC/tracks/hTofHitCheck"), cutTracks[0].hasTOF(), cutTracks[1].hasTOF());
    fillCollisionQcHistos<2>(collision, runIndex); // fill QC histograms after track selections

    // fill raw histograms according to total charge
    switch (totalCharge) {
      case 0:
        fillTrack2dHistos<2, 0>(positivePt, negativePt, positiveEta, negativeEta, positivePhi, negativePhi);
        fillSystemHistos<0, 0, 0>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        rSystem.fill(HIST("system/all/unlike-sign/hRecoSettingVsM"), mass, collision.flags());
        break;

      case 2:
        fillTrack2dHistos<2, 1>(positivePt, negativePt, positiveEta, negativeEta, positivePhi, negativePhi);
        fillSystemHistos<0, 0, 1>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        break;

      case -2:
        fillTrack2dHistos<2, 2>(positivePt, negativePt, positiveEta, negativeEta, positivePhi, negativePhi);
        fillSystemHistos<0, 0, 2>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        break;

      default:
        break;
    }

    // apply cuts to system
    if (!systemPassesCuts(system)) {
      return;
    }

    // fill histograms for system passing cuts
    switch (totalCharge) {
      case 0:
        fillCollisionQcHistos<3>(collision, runIndex);
        for (const auto& cutTrack : cutTracks) {
          fillTrackQcHistos<3>(cutTrack);
        }
        fillTrack2dHistos<3, 0>(positivePt, negativePt, positiveEta, negativeEta, positivePhi, negativePhi);
        fillSystemHistos<1, 0, 0>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        if (onon) {
          fillSystemHistos<1, 1, 0>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        }
        if (xnon) {
          fillSystemHistos<1, 2, 0>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        }
        if (onxn) {
          fillSystemHistos<1, 3, 0>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        }
        if (xnxn) {
          fillSystemHistos<1, 4, 0>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        }
        break;

      case 2:
        fillTrack2dHistos<3, 1>(positivePt, negativePt, positiveEta, negativeEta, positivePhi, negativePhi);
        fillSystemHistos<1, 0, 1>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        if (onon) {
          fillSystemHistos<1, 1, 1>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        }
        if (xnon) {
          fillSystemHistos<1, 2, 1>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        }
        if (onxn) {
          fillSystemHistos<1, 3, 1>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        }
        if (xnxn) {
          fillSystemHistos<1, 4, 1>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        }
        break;

      case -2:
        fillTrack2dHistos<3, 2>(positivePt, negativePt, positiveEta, negativeEta, positivePhi, negativePhi);
        fillSystemHistos<1, 0, 2>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        if (onon) {
          fillSystemHistos<1, 1, 2>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        }
        if (xnon) {
          fillSystemHistos<1, 2, 2>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        }
        if (onxn) {
          fillSystemHistos<1, 3, 2>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        }
        if (xnxn) {
          fillSystemHistos<1, 4, 2>(mass, pT, rapidity, systemPhi, phiRandom, phiCharge);
        }
        break;

      default:
        break;
    }
  }

  template <typename C, typename T>
  void processMC(C const& mcCollision, T const& mcParticles, const int runNumber)
  {
    rMC.fill(HIST("MC/collisions/hLocalBC"), mcCollision.globalBC() % o2::constants::lhc::LHCMaxBunches);
    rMC.fill(HIST("MC/collisions/hPosX"), mcCollision.posX());
    rMC.fill(HIST("MC/collisions/hPosY"), mcCollision.posY());
    rMC.fill(HIST("MC/collisions/hPosZ"), mcCollision.posZ());

    std::vector<decltype(mcParticles.begin())> cutMcParticles;
    std::vector<ROOT::Math::PxPyPzMVector> mcParticlesLVs;

    for (auto const& mcParticle : mcParticles) {
      rMC.fill(HIST("MC/tracks/all/hPdgCode"), mcParticle.pdgCode());
      rMC.fill(HIST("MC/tracks/all/hProducedByGenerator"), mcParticle.producedByGenerator());
      rMC.fill(HIST("MC/tracks/all/hIsPhysicalPrimary"), mcParticle.isPhysicalPrimary());
      rMC.fill(HIST("MC/tracks/all/hPt"), pt(mcParticle.px(), mcParticle.py()));
      rMC.fill(HIST("MC/tracks/all/hEta"), eta(mcParticle.px(), mcParticle.py(), mcParticle.pz()));
      rMC.fill(HIST("MC/tracks/all/hPhi"), phi(mcParticle.px(), mcParticle.py()));
      rMC.fill(HIST("MC/tracks/all/hE"), mcParticle.e());
      if (mcParticle.producedByGenerator()) {
        rMC.fill(HIST("MC/tracks/prodByGen/hPdgCode"), mcParticle.pdgCode());
        rMC.fill(HIST("MC/tracks/prodByGen/hProducedByGenerator"), mcParticle.producedByGenerator());
        rMC.fill(HIST("MC/tracks/prodByGen/hIsPhysicalPrimary"), mcParticle.isPhysicalPrimary());
        rMC.fill(HIST("MC/tracks/prodByGen/hPt"), pt(mcParticle.px(), mcParticle.py()));
        rMC.fill(HIST("MC/tracks/prodByGen/hEta"), eta(mcParticle.px(), mcParticle.py(), mcParticle.pz()));
        rMC.fill(HIST("MC/tracks/prodByGen/hPhi"), phi(mcParticle.px(), mcParticle.py()));
        rMC.fill(HIST("MC/tracks/prodByGen/hE"), mcParticle.e());
      }
      if (mcParticle.isPhysicalPrimary()) {
        rMC.fill(HIST("MC/tracks/primaries/hPdgCode"), mcParticle.pdgCode());
        rMC.fill(HIST("MC/tracks/primaries/hProducedByGenerator"), mcParticle.producedByGenerator());
        rMC.fill(HIST("MC/tracks/primaries/hIsPhysicalPrimary"), mcParticle.isPhysicalPrimary());
        rMC.fill(HIST("MC/tracks/primaries/hPt"), pt(mcParticle.px(), mcParticle.py()));
        rMC.fill(HIST("MC/tracks/primaries/hEta"), eta(mcParticle.px(), mcParticle.py(), mcParticle.pz()));
        rMC.fill(HIST("MC/tracks/primaries/hPhi"), phi(mcParticle.px(), mcParticle.py()));
        rMC.fill(HIST("MC/tracks/primaries/hE"), mcParticle.e());
      }
      if (mcParticle.has_daughters()) {
        rMC.fill(HIST("MC/tracks/all/hMotherPdgCode"), mcParticle.pdgCode());
        if (mcParticle.pdgCode() != kRho770_0) {
          continue; // consider only rho0s
        }
        for (const auto& daughter : mcParticle.template daughters_as<T>()) {
          if (!daughter.isPhysicalPrimary() || std::abs(daughter.pdgCode()) != kPiPlus) {
            continue;
          }
          cutMcParticles.push_back(daughter);
          ROOT::Math::PxPyPzMVector pionLV;
          pionLV.SetPxPyPzE(daughter.px(), daughter.py(), daughter.pz(), daughter.e());
          mcParticlesLVs.push_back(pionLV);
        }
      }
    }
    rMC.fill(HIST("MC/collisions/hNPions"), cutMcParticles.size());

    if (static_cast<int>(cutMcParticles.size()) != nExpectedPions) { // further consider only two pion systems
      return;
    }
    if (mcParticlesLVs.size() != cutMcParticles.size()) { // sanity check
      return;
    }
    if (tracksTotalChargeMC(cutMcParticles) != 0) { // shouldn't happen in theory
      return;
    }

    // swap the order of the two pions if the first is negative (negative PDG code)
    if (cutMcParticles[0].pdgCode() < 0) {
      std::swap(cutMcParticles[0], cutMcParticles[1]);
      std::swap(mcParticlesLVs[0], mcParticlesLVs[1]);
    }

    ROOT::Math::PxPyPzMVector system = reconstructSystem(mcParticlesLVs);
    float mass = system.M();
    float pT = system.Pt();
    float rapidity = system.Rapidity();
    float systemPhi = system.Phi() + o2::constants::math::PI;
    float phiCharge = getDeltaPhi(mcParticlesLVs);
    float phiRandom = getDeltaPhi(mcParticlesLVs, true);

    rMC.fill(HIST("MC/tracks/2D/hPt"), pt(cutMcParticles[0].px(), cutMcParticles[0].py()), pt(cutMcParticles[1].px(), cutMcParticles[1].py()));
    rMC.fill(HIST("MC/tracks/2D/hEta"), eta(cutMcParticles[0].px(), cutMcParticles[0].py(), cutMcParticles[0].pz()), eta(cutMcParticles[1].px(), cutMcParticles[1].py(), cutMcParticles[1].pz()));
    rMC.fill(HIST("MC/tracks/2D/hPhi"), phi(cutMcParticles[0].px(), cutMcParticles[0].py()), phi(cutMcParticles[1].px(), cutMcParticles[1].py()));
    rMC.fill(HIST("MC/tracks/2D/hE"), cutMcParticles[0].e(), cutMcParticles[1].e());

    rMC.fill(HIST("MC/system/hM"), mass);
    rMC.fill(HIST("MC/system/hPt"), pT);
    rMC.fill(HIST("MC/system/hPtVsM"), mass, pT);
    rMC.fill(HIST("MC/system/hPt2VsM"), mass, pT * pT);
    rMC.fill(HIST("MC/system/hPt2"), pT * pT);
    rMC.fill(HIST("MC/system/hY"), rapidity);
    rMC.fill(HIST("MC/system/hPhi"), systemPhi);
    rMC.fill(HIST("MC/system/hPhiRandom"), phiRandom);
    rMC.fill(HIST("MC/system/hPhiCharge"), phiCharge);
    rMC.fill(HIST("MC/system/hPhiRandomVsM"), mass, phiRandom);
    rMC.fill(HIST("MC/system/hPhiChargeVsM"), mass, phiCharge);
    rMC.fill(HIST("MC/system/hPhiRandomVsPt"), pT, phiRandom);
    rMC.fill(HIST("MC/system/hPhiChargeVsPt"), pT, phiCharge);

    if (systemPassesCuts(system)) {
      rMC.fill(HIST("MC/system/selected/hM"), mass);
      rMC.fill(HIST("MC/system/selected/hPt"), pT);
      rMC.fill(HIST("MC/system/selected/hPtVsM"), mass, pT);
      rMC.fill(HIST("MC/system/selected/hPt2"), pT * pT);
      rMC.fill(HIST("MC/system/selected/hY"), rapidity);
      rMC.fill(HIST("MC/system/selected/hPhi"), systemPhi);
      rMC.fill(HIST("MC/system/selected/hPhiRandom"), phiRandom);
      rMC.fill(HIST("MC/system/selected/hPhiCharge"), phiCharge);
      rMC.fill(HIST("MC/system/selected/hPhiRandomVsM"), mass, phiRandom);
      rMC.fill(HIST("MC/system/selected/hPhiChargeVsM"), mass, phiCharge);
    }

    // fill genTree
    genTree(runNumber,
            mcCollision.globalBC(), mcCollision.globalBC() % o2::constants::lhc::LHCMaxBunches,
            mcCollision.posX(), mcCollision.posY(), mcCollision.posZ(),
            cutMcParticles[0].pdgCode(), cutMcParticles[1].pdgCode(),
            pt(cutMcParticles[0].px(), cutMcParticles[0].py()), pt(cutMcParticles[1].px(), cutMcParticles[1].py()),
            eta(cutMcParticles[0].px(), cutMcParticles[0].py(), cutMcParticles[0].pz()), eta(cutMcParticles[1].px(), cutMcParticles[1].py(), cutMcParticles[1].pz()),
            phi(cutMcParticles[0].px(), cutMcParticles[0].py()), phi(cutMcParticles[1].px(), cutMcParticles[1].py()),
            cutMcParticles[0].e(), cutMcParticles[1].e(),
            mass, pT, rapidity, systemPhi, phiCharge, phiRandom);
  }

  void processSGdata(FullUdSgCollisions::iterator const& collision, FullUdTracks const& tracks)
  {
    int runIndex = getRunIndex(collision.runNumber(), runNumbers);
    rQC.fill(HIST("QC/collisions/hSelectionCounter"), 0); // all collisions
    rQC.fill(HIST("QC/collisions/hSelectionCounterPerRun"), 0, runIndex);

    if (cutGapSide && collision.gapSide() != gapSide) {
      return;
    }
    if (useTrueGap && (collision.gapSide() != sgSelector.trueGap(collision, cutTrueGapSideFV0, cutTrueGapSideFT0A, cutTrueGapSideFT0C, cutTrueGapSideZDC))) { // check true gap side
      return;
    }
    rQC.fill(HIST("QC/collisions/hSelectionCounter"), 1); // only double-gap collisions
    rQC.fill(HIST("QC/collisions/hSelectionCounterPerRun"), 1, runIndex);

    processReco(collision, tracks, runIndex);
  }
  PROCESS_SWITCH(UpcRhoAnalysis, processSGdata, "analyse SG data", true);

  void processDGdata(FullUdDgCollisions::iterator const& collision, FullUdTracks const& tracks)
  {
    int runIndex = getRunIndex(collision.runNumber(), runNumbers);
    rQC.fill(HIST("QC/collisions/hSelectionCounter"), 0); // all collisions
    rQC.fill(HIST("QC/collisions/hSelectionCounterPerRun"), 0, runIndex);
    rQC.fill(HIST("QC/collisions/hSelectionCounter"), 1); // no single-gap collisions in dataset
    rQC.fill(HIST("QC/collisions/hSelectionCounterPerRun"), 1, runIndex);

    processReco(collision, tracks, runIndex);
  }
  PROCESS_SWITCH(UpcRhoAnalysis, processDGdata, "analyse DG data", false);

  void processMCdata(aod::UDMcCollisions::iterator const& mcCollision, aod::UDMcParticles const& mcParticles)
  {
    processMC(mcCollision, mcParticles, -1);
  }
  PROCESS_SWITCH(UpcRhoAnalysis, processMCdata, "analyse MC data", false);

  void processMCdataWithBCs(aod::UDMcCollisions::iterator const& mcCollision, aod::UDMcParticles const& mcParticles, aod::BCs const& bcs)
  {
    int runNumber = -1;
    if (bcs.size() != 0) {
      auto bc = bcs.begin();
      runNumber = bc.runNumber();
    }
    processMC(mcCollision, mcParticles, runNumber);
  }
  PROCESS_SWITCH(UpcRhoAnalysis, processMCdataWithBCs, "analyse MC data with BCs (only with on-the-fly skimming)", false);

  void processResolution(aod::UDMcCollisions::iterator const& mcCollision, soa::SmallGroups<FullUdSgCollisionsWithMcLabels>& collisions,
                         FullUdTracksWithMcLabels const& tracks, aod::UDMcParticles const& mcParticles)
  {
    // initialise variables with dummy values in case the event is not reconstructed
    bool isGenInAxE = true, isRecoInAxE = true;

    uint64_t genGlobalBC = 0;
    uint genLocalBC = 9999;

    float genPosX = -999.0, genPosY = -999.0, genPosZ = -999.0;

    uint recoRunNumber = 0;
    uint64_t recoGlobalBC = 0;
    uint recoLocalBC = 9999;

    float recoPosX = -999.0, recoPosY = -999.0, recoPosZ = -999.0;

    int genTrackOnePDG = -999, genTrackTwoPDG = -999;
    float genTrackOnePt = -999.0, genTrackTwoPt = -999.0, genTrackOneEta = -999.0, genTrackTwoEta = -999.0, genTrackOnePhi = -999.0, genTrackTwoPhi = -999.0;

    float genSystemM = -999.0, genSystemPt = -999.0, genSystemRapidity = -999.0, genSystemPhi = -999.0, genDeltaPhiCharge = -999.0, genDeltaPhiRandom = -999.0;

    int recoTrackOneCharge = -999, recoTrackTwoCharge = -999;
    float recoTrackOnePt = -999.0, recoTrackTwoPt = -999.0, recoTrackOneEta = -999.0, recoTrackTwoEta = -999.0, recoTrackOnePhi = -999.0, recoTrackTwoPhi = -999.0;
    bool recoTrackOneHasTOF = false, recoTrackTwoHasTOF = false;

    float recoSystemM = -999.0, recoSystemPt = -999.0, recoSystemRapidity = -999.0, recoSystemPhi = -999.0, recoDeltaPhiCharge = -999.0, recoDeltaPhiRandom = -999.0;

    // begin with McCollision and McParticles to fill the generated variables
    genGlobalBC = mcCollision.globalBC();
    genLocalBC = genGlobalBC % o2::constants::lhc::LHCMaxBunches;

    genPosX = mcCollision.posX();
    genPosY = mcCollision.posY();
    genPosZ = mcCollision.posZ();

    std::vector<decltype(mcParticles.begin())> cutMcParticles;
    cutMcParticles.reserve(mcParticles.size());
    for (const auto& mcParticle : mcParticles) {
      if (!mcParticle.isPhysicalPrimary()) { // PDG code check only as a safeguard, only pions should be primaries
        continue;
      }
      cutMcParticles.push_back(mcParticle);
    }

    // some safeguards
    if (static_cast<int>(cutMcParticles.size()) != nExpectedPions || tracksTotalChargeMC(cutMcParticles) != 0) {
      return; // invalid event, skip to next MCCollision
    }

    // shuffle the vector to make sure the positive pion is always the first element
    if (cutMcParticles[0].pdgCode() < 0) {
      std::swap(cutMcParticles[0], cutMcParticles[1]);
    }

    // store global indices of the two pions for later matching with reconstructed tracks
    int64_t genTrackOneGlobalIndex = cutMcParticles[0].globalIndex();
    int64_t genTrackTwoGlobalIndex = cutMcParticles[1].globalIndex();

    // re-fill the generated kinematic variables for the two pions
    genTrackOnePDG = cutMcParticles[0].pdgCode();
    genTrackTwoPDG = cutMcParticles[1].pdgCode();
    genTrackOnePt = pt(cutMcParticles[0].px(), cutMcParticles[0].py());
    genTrackTwoPt = pt(cutMcParticles[1].px(), cutMcParticles[1].py());
    genTrackOneEta = eta(cutMcParticles[0].px(), cutMcParticles[0].py(), cutMcParticles[0].pz());
    genTrackTwoEta = eta(cutMcParticles[1].px(), cutMcParticles[1].py(), cutMcParticles[1].pz());
    genTrackOnePhi = phi(cutMcParticles[0].px(), cutMcParticles[0].py());
    genTrackTwoPhi = phi(cutMcParticles[1].px(), cutMcParticles[1].py());

    ROOT::Math::PxPyPzMVector genPiPos(cutMcParticles[0].px(), cutMcParticles[0].py(), cutMcParticles[0].pz(), o2::constants::physics::MassPionCharged);
    ROOT::Math::PxPyPzMVector genPiNeg(cutMcParticles[1].px(), cutMcParticles[1].py(), cutMcParticles[1].pz(), o2::constants::physics::MassPionCharged);

    // reconstruct the mother partice and check its kinematic variables
    ROOT::Math::PxPyPzMVector genSystem = reconstructSystem({genPiPos, genPiNeg});
    genSystemM = genSystem.M();
    genSystemPt = genSystem.Pt();
    genSystemRapidity = genSystem.Rapidity();
    genSystemPhi = genSystem.Phi() + o2::constants::math::PI;
    genDeltaPhiCharge = getDeltaPhi({genPiPos, genPiNeg});
    genDeltaPhiRandom = getDeltaPhi({genPiPos, genPiNeg}, true);

    if (!systemPassesCuts(genSystem)) {
      isGenInAxE = false; // generated system outside of acceptance
    }

    rResolution.fill(HIST("MC/resolution/collisions/hMatch"), collisions.size());

    if (collisions.size() != 1) {
      isRecoInAxE = false; // McCollision should be reconstructed in exactly one Collision, otherwise the event is invalid
    } else {
      // access the collision and tracks from the reconstructed event
      for (const auto& collision : collisions) {

        recoRunNumber = collision.runNumber();
        recoGlobalBC = collision.globalBC();
        recoLocalBC = recoGlobalBC % o2::constants::lhc::LHCMaxBunches;

        recoPosX = collision.posX();
        recoPosY = collision.posY();
        recoPosZ = collision.posZ();

        rResolution.fill(HIST("MC/resolution/collisions/1D/hLocalBC"), recoLocalBC - genLocalBC);
        rResolution.fill(HIST("MC/resolution/collisions/1D/hPosX"), recoPosX - genPosX);
        rResolution.fill(HIST("MC/resolution/collisions/1D/hPosY"), recoPosY - genPosY);
        rResolution.fill(HIST("MC/resolution/collisions/1D/hPosZ"), recoPosZ - genPosZ);
        rResolution.fill(HIST("MC/resolution/collisions/2D/hLocalBCVsLocalBC"), genLocalBC, recoLocalBC);
        rResolution.fill(HIST("MC/resolution/collisions/2D/hPosXVsPosX"), genPosX, recoPosX);
        rResolution.fill(HIST("MC/resolution/collisions/2D/hPosYVsPosY"), genPosY, recoPosY);
        rResolution.fill(HIST("MC/resolution/collisions/2D/hPosZVsPosZ"), genPosZ, recoPosZ);

        if (!collisionPassesCuts(collision, -1)) { // apply collision cuts
          isRecoInAxE = false;
          break;
        }

        auto groupedTracks = tracks.sliceBy(perUdCollision, collision.globalIndex());
        std::vector<decltype(groupedTracks.begin())> cutTracks; // store selected tracks
        cutTracks.reserve(groupedTracks.size());
        int tofHitCounter = 0;
        for (const auto& track : groupedTracks) {
          if (!trackPassesCuts(track, -1, tofHitCounter)) { // apply track cuts
            continue;
          }
          cutTracks.push_back(track);
        }
        // sanity check
        if (static_cast<int>(cutTracks.size()) != nExpectedPions || tracksTotalCharge(cutTracks) != 0 || (!cutTracks[0].has_udMcParticle() || !cutTracks[1].has_udMcParticle())) {
          isRecoInAxE = false; // invalid event
          break;
        }

        if (requireTofHits && tofHitCounter < tracksMinTofHitsCut) { // require at least one track with TOF hit
          isRecoInAxE = false;
          break;
        }
        if (applyPid && !tracksPassPID(cutTracks)) {
          isRecoInAxE = false;
          break;
        }

        if (cutTracks[0].sign() < 0) {
          std::swap(cutTracks[0], cutTracks[1]); // this assumes that charge gets reconstructed correctly, which seems to be the case
        }

        recoTrackOneCharge = cutTracks[0].sign();
        recoTrackTwoCharge = cutTracks[1].sign();
        recoTrackOnePt = pt(cutTracks[0].px(), cutTracks[0].py());
        recoTrackTwoPt = pt(cutTracks[1].px(), cutTracks[1].py());
        recoTrackOneEta = eta(cutTracks[0].px(), cutTracks[0].py(), cutTracks[0].pz());
        recoTrackTwoEta = eta(cutTracks[1].px(), cutTracks[1].py(), cutTracks[1].pz());
        recoTrackOnePhi = phi(cutTracks[0].px(), cutTracks[0].py());
        recoTrackTwoPhi = phi(cutTracks[1].px(), cutTracks[1].py());
        recoTrackOneHasTOF = cutTracks[0].hasTOF();
        recoTrackTwoHasTOF = cutTracks[1].hasTOF();

        ROOT::Math::PxPyPzMVector recoPiPos(cutTracks[0].px(), cutTracks[0].py(), cutTracks[0].pz(), o2::constants::physics::MassPionCharged);
        ROOT::Math::PxPyPzMVector recoPiNeg(cutTracks[1].px(), cutTracks[1].py(), cutTracks[1].pz(), o2::constants::physics::MassPionCharged);
        ROOT::Math::PxPyPzMVector recoSystem = reconstructSystem({recoPiPos, recoPiNeg});

        recoSystemM = recoSystem.M();
        recoSystemPt = recoSystem.Pt();
        recoSystemRapidity = recoSystem.Rapidity();
        recoSystemPhi = recoSystem.Phi() + o2::constants::math::PI;
        recoDeltaPhiCharge = getDeltaPhi({recoPiPos, recoPiNeg});
        recoDeltaPhiRandom = getDeltaPhi({recoPiPos, recoPiNeg}, true);

        if (!systemPassesCuts(recoSystem)) {
          isRecoInAxE = false;
          break;
        }
        if (cutTracks[0].udMcParticle().globalIndex() != genTrackOneGlobalIndex || cutTracks[1].udMcParticle().globalIndex() != genTrackTwoGlobalIndex) {
          isRecoInAxE = false;
          break;
        }

        rResolution.fill(HIST("MC/resolution/tracks/1D/hPt"), 1.0 / recoTrackOnePt - 1.0 / genTrackOnePt);
        rResolution.fill(HIST("MC/resolution/tracks/1D/hPt"), 1.0 / recoTrackTwoPt - 1.0 / genTrackTwoPt);
        rResolution.fill(HIST("MC/resolution/tracks/1D/hEta"), recoTrackOneEta - genTrackOneEta);
        rResolution.fill(HIST("MC/resolution/tracks/1D/hEta"), recoTrackTwoEta - genTrackTwoEta);
        rResolution.fill(HIST("MC/resolution/tracks/1D/hPhi"), recoTrackOnePhi - genTrackOnePhi);
        rResolution.fill(HIST("MC/resolution/tracks/1D/hPhi"), recoTrackTwoPhi - genTrackTwoPhi);
        rResolution.fill(HIST("MC/resolution/tracks/2D/hPtVsPt"), genTrackOnePt, recoTrackOnePt);
        rResolution.fill(HIST("MC/resolution/tracks/2D/hPtVsPt"), genTrackTwoPt, recoTrackTwoPt);
        rResolution.fill(HIST("MC/resolution/tracks/2D/hEtaVsEta"), genTrackOneEta, recoTrackOneEta);
        rResolution.fill(HIST("MC/resolution/tracks/2D/hEtaVsEta"), genTrackTwoEta, recoTrackTwoEta);
        rResolution.fill(HIST("MC/resolution/tracks/2D/hPhiVsPhi"), genTrackOnePhi, recoTrackOnePhi);
        rResolution.fill(HIST("MC/resolution/tracks/2D/hPhiVsPhi"), genTrackTwoPhi, recoTrackTwoPhi);

        rResolution.fill(HIST("MC/resolution/system/1D/hM"), recoSystemM - genSystemM);
        rResolution.fill(HIST("MC/resolution/system/1D/hPt"), recoSystemPt - genSystemPt);
        rResolution.fill(HIST("MC/resolution/system/1D/hY"), recoSystemRapidity - genSystemRapidity);
        rResolution.fill(HIST("MC/resolution/system/1D/hPhi"), recoSystemPhi - genSystemPhi);
        rResolution.fill(HIST("MC/resolution/system/1D/hDeltaPhiCharge"), recoDeltaPhiCharge - genDeltaPhiCharge);
        rResolution.fill(HIST("MC/resolution/system/1D/hDeltaPhiRandom"), recoDeltaPhiRandom - genDeltaPhiRandom);
        rResolution.fill(HIST("MC/resolution/system/2D/hMVsM"), genSystemM, recoSystemM);
        rResolution.fill(HIST("MC/resolution/system/2D/hPtVsPt"), genSystemPt, recoSystemPt);
        rResolution.fill(HIST("MC/resolution/system/2D/hYVsY"), genSystemRapidity, recoSystemRapidity);
        rResolution.fill(HIST("MC/resolution/system/2D/hPhiVsPhi"), genSystemPhi, recoSystemPhi);
        rResolution.fill(HIST("MC/resolution/system/2D/hDeltaPhiChargeVsDeltaPhiCharge"), genDeltaPhiCharge, recoDeltaPhiCharge);
        rResolution.fill(HIST("MC/resolution/system/2D/hDeltaPhiRandomVsDeltaPhiRandom"), genDeltaPhiRandom, recoDeltaPhiRandom);
      }
    }

    resolutionTree(isGenInAxE, isRecoInAxE,
                   genGlobalBC, genLocalBC,
                   genPosX, genPosY, genPosZ,
                   genTrackOnePDG, genTrackTwoPDG, genTrackOnePt, genTrackTwoPt, genTrackOneEta, genTrackTwoEta, genTrackOnePhi, genTrackTwoPhi,
                   genSystemM, genSystemPt, genSystemRapidity, genSystemPhi, genDeltaPhiCharge, genDeltaPhiRandom,
                   recoRunNumber, recoGlobalBC, recoLocalBC,
                   recoPosX, recoPosY, recoPosZ,
                   recoTrackOneCharge, recoTrackTwoCharge, recoTrackOnePt, recoTrackTwoPt, recoTrackOneEta, recoTrackTwoEta, recoTrackOnePhi, recoTrackTwoPhi, recoTrackOneHasTOF, recoTrackTwoHasTOF,
                   recoSystemM, recoSystemPt, recoSystemRapidity, recoSystemPhi, recoDeltaPhiCharge, recoDeltaPhiRandom);
  }
  PROCESS_SWITCH(UpcRhoAnalysis, processResolution, "check resolution of kinematic variables", false);
};

WorkflowSpec defineDataProcessing(ConfigContext const& cfgc)
{
  return WorkflowSpec{
    o2::framework::adaptAnalysisTask<UpcRhoAnalysis>(cfgc)};
}
