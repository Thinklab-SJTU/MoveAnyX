#pragma once
#include "CoreMinimal.h"
#include "ReplayRobotStepTargets.h"
#include "ReplayRobotFootGrounding.h"
#include "EgoStairPolicy.h"
class UAnimSequence;

// Explicit Mixamo-only adapter. Source curves provide timing, never SMPL
// world-space goals. Terrain, rigid sole geometry and anchors belong to G1.
struct FReplayMixamoStair
{
    struct FFoot
    {
        bool bPlanted=false, bHasPlan=false;
        bool bEntrySwing=false;
        FTransform Anchor=FTransform::Identity, Start=FTransform::Identity, Goal=FTransform::Identity;
        EgoStairs::FPlan Plan;
        float StartPhase=0.f;
        int32 Contacts=0;
        bool bSourceGaitLanding=false;
        float DescentPreparationZ=0.f;
        float DescentClearPhase=0.f;
        float SupportRollDegrees=0.f;
    } Feet[2];
    struct FSourceGait
    {
        bool Contact=false;
        float Swing=0.f,Remaining=0.f;
        FVector LandingProbe=FVector::ZeroVector;
    } SourceGait[2];
    bool bUseSourceGait=false;
    FReplayRobotStepTargets Geometry;
    FVector ContactOffset[2];
    EgoStairs::FSettings Settings;
    bool bActive=false, bExiting=false, bHasVisible=false;
    float EntrySeconds=0.f, ExitSeconds=0.f, PelvisOffset=0.f;
    float PelvisAdvance=0.f;
    FTransform LastVisible[2], EntryFeet[2], ExitFeet[2];
    TArray<FTransform> LastAcceptedPose;
    FTransform LastAcceptedComponent;
    FVector LastHeading=FVector::ForwardVector;
    int32 CandidateQueries=0, RejectedCandidates=0;
    void ObserveFlat(UPoseableMeshComponent* Mesh);
    bool IsActive() const { return bActive; }
    TSharedRef<FJsonObject> Evaluate(UPoseableMeshComponent* Mesh, UAnimSequence* Source,
        bool bStairMode,float SourceTime,const FVector& Velocity,float Dt,bool bApply,
        FReplayRobotFootGrounding& Flat);
};
