#pragma once
#include "CoreMinimal.h"
#include "ReplayRobotBodyIK.h"
#include "ReplaySoleGeometry.h"
#include "ReplayRobotPlantLock.h"
#include "ReplayFootContactFrame.h"
#include "ReplayTransportPivot.h"
// G1 playback adapter with external hints or G1-only contact inference.
// Targets use the actual G1 foot geometry and the current world floor.
struct FReplayRobotFootGrounding {
 TWeakObjectPtr<USkeletalMesh> CachedMesh;
 FReplaySoleGeometry Soles;
 float ContactWeights[2]={};
 float ContactVelocities[2]={};
 bool bContactInitialized=false;
 bool bUsingG1Motion=false;
 // Material-point speed from raw world poses, never from a corrected ankle.
 FTransform PreviousRawAnkle[2];
 bool bHasRawAnkleHistory[2]={};
 bool bEnableFootLock=false;
 // Only explicit new-policy walking phases require a supporting sole.
 // This is vertical contact, not a world XY plant or a flat-foot constraint.
 bool bRequireWalkingSupport=false;
 // Native-prop acceptance verifies the displayed rolling material point too.
 // Legacy replay keeps its existing ankle-target solve.
 bool bRefineRollingMaterialContact=false;
 FReplayFootContactFrame ContactFrame;
 FReplayTransportPivot Transport;
 FReplayRobotBodyIK TransportBody;
 FReplayRobotPlantLock Plants[2];
 // Toe/edge contact is not yet an immutable whole-foot plant. Keep the initial
 // contact's planar position while rolling the rigid sole onto the floor.
 struct FLanding
 {
  bool bActive=false, bReady=false;
  int32 Vertex=INDEX_NONE;
  float Seconds=0.f, Duration=.16f, StartGap=0.f, InitialPlanarShiftCm=0.f, LostContactSeconds=0.f;
  // Centimeter offset in ankle orientation, including component/import scale.
  FVector ContactWorld=FVector::ZeroVector, ContactOffsetCm=FVector::ZeroVector;
  FQuat StartRotation=FQuat::Identity, FlatRotation=FQuat::Identity;
  FTransform Target=FTransform::Identity, LastSolved=FTransform::Identity;
 } Landings[2];
 FReplayRobotBodyIK Body, LockBody;
 TOptional<TPair<int32,FVector2D>> KneeBounds[2];
 TSharedRef<FJsonObject> Evaluate(UPoseableMeshComponent* Mesh, bool bApply,
     float DeltaSeconds, float LeftContact, float RightContact, float LeftSoleClearanceCm, float RightSoleClearanceCm,
     bool bInferFromG1Motion=false, bool bPreserveAuthoredArms=false,
     int32 SupportOverride=INDEX_NONE, float SwingClearanceCm=0.f, bool bCarryTransport=false,
     bool bSettleSwing=false, const FReplayCarryStep* SwingStep=nullptr,
     const FVector* AuthoredCarryAnkles=nullptr);
};
