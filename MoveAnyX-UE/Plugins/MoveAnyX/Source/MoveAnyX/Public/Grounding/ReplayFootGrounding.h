#pragma once
#include "CoreMinimal.h"
#include "ReplayFootPlantLock.h"
#include "ReplaySoleGeometry.h"
#include "HumanoidRig.h"
#include "ReplayHumanBodyIK.h"
#include "ReplayTransportPivot.h"

class UPoseableMeshComponent;
class USkeletalMesh;
class FJsonObject;

// Pose adaptation for rigs with a separate forefoot joint.
struct FReplayFootGrounding
{
    static bool Supports(const USkeletalMesh& Asset);
    TWeakObjectPtr<USkeletalMesh> CachedMesh;
    FReplaySoleGeometry Soles;
    HumanoidRig::FLeg Legs[2];
    FName PelvisBone;
    FReplayTransportPivot Transport;
    TOptional<FVector2D> CarryKneeBounds[2];
    float VerticalOffsets[2] = {0.0f, 0.0f};
    double PreviousRawAnkleHeight[2]={0.,0.};
    bool bHasRawAnkleHeight[2]={false,false};
    FQuat PreviousRawAnkleRotation[2]={FQuat::Identity,FQuat::Identity};
    bool bHasRawAnkleRotation[2]={false,false};
    FVector PreviousRawAnkleWorld[2]={FVector::ZeroVector,FVector::ZeroVector};
    FVector PreviousBodySide=FVector::ZeroVector;
    bool bHasTurnHistory=false;
    double NavigationSpeed[2]={};
    bool bTurnReplant[2]={false,false};
    bool bEnableFootLock = false;
    FReplayFootPlantLock Plants[2];
    int32 PlantVertices[2] = {INDEX_NONE,INDEX_NONE};
    FReplayHumanBodyIK HumanBodyIK;
    FQuat CapturedToe[2] = {FQuat::Identity,FQuat::Identity};
    // A human foot follows its authored ankle/toe roll from the first contact.
    // Only a successfully settled pose becomes an immutable whole-foot plant.
    struct FLanding
    {
        bool bActive=false, bReady=false, bRollSettled=true;
        double Seconds=0., StableSeconds=0., StartGap=0., StartToeDown=0., StartAnkleSoleHeight=0., DepartingSeconds=0., HeelRollDegrees=0., HeelRollSpeed=0.;
        int32 Vertex=INDEX_NONE;
        FVector ContactWorld=FVector::ZeroVector;
        FVector BodySideAtContact=FVector::ZeroVector;
        FTransform LastSolved=FTransform::Identity;
        FQuat LastToeLocal=FQuat::Identity;
    } Landings[2];
    // Free motion has no prop wrist targets; keep authored limb shape while
    // sharing small vertical alignment errors with the pelvis.
    double FreeMotionRootHeight=0.;
    bool bHasFreeMotionRootHeight=false;
    TMap<int32,FVector> PreviousRawFootVertices[2];
    FTransform PreviousAppliedAnkle[2]={FTransform::Identity,FTransform::Identity};
    FQuat PreviousAppliedToe[2]={FQuat::Identity,FQuat::Identity};
    bool bHasPreviousAppliedPose[2]={false,false};
    TSharedRef<FJsonObject> Evaluate(UPoseableMeshComponent* Mesh, bool bApply, float DeltaSeconds,
        bool bFreeMotion=false, int32 PreferredSupport=INDEX_NONE, bool bCarryTransport=false,
        bool bSettleSwing=false, const FReplayCarryStep* SwingStep=nullptr,
        const FVector* AuthoredCarryAnkles=nullptr);
    void RefreshCarryReadback(UPoseableMeshComponent* Mesh, TSharedRef<FJsonObject> Result);
};
