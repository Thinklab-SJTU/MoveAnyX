#pragma once
#include "CoreMinimal.h"
#include "ReplayRobotBodyIK.h"
class UEgoDropProfile;
class UPrimitiveComponent;

// Explicit Mixamo jump_down_rail only. No automatic call from replay/HOI.
// Terrain anchors and physical palm geometry belong to G1; source contributes
// contact timing only. Native arm/thumb rotations and bounded root/leg reach
// compensation are solved without changing bone length.
struct FReplayMixamoDropContact
{
    FReplayRobotBodyIK Profile, ReachBody;
    TWeakObjectPtr<USkeletalMesh> GeometryMesh;
    FVector PalmOffset=FVector::ZeroVector, PalmNormal=FVector::ZeroVector;
    FVector FingerAxis=FVector::ZeroVector, AcrossAxis=FVector::ZeroVector;
    TArray<FVector> HandSurface, PalmSurface;
    TArray<uint32> HandVertices;
    struct FHandPose { double ThumbAngle=0., ThumbSpread=0.; TArray<FVector> Surface; };
    TArray<FHandPose> HandPoses;
    int32 ThumbBone=INDEX_NONE, ThumbSpreadBone=INDEX_NONE, ContactHandPose=0;
    FVector ThumbAxis=FVector::ZeroVector, ContactPalmOffset=FVector::ZeroVector;
    FQuat ThumbRest=FQuat::Identity, ThumbSpreadRest=FQuat::Identity;
    FVector ThumbSpreadAxis=FVector::ZeroVector;
    double ContactTiltDegrees=0.;
    TArray<FVector> MeasureHand(UPoseableMeshComponent* Mesh) const;
    TWeakObjectPtr<UPrimitiveComponent> Support;
    FTransform SupportTransform=FTransform::Identity;
    FVector Anchor=FVector::ZeroVector, Normal=FVector::UpVector, Forward=FVector::ForwardVector;
    FTransform ContactWrist=FTransform::Identity, ReachStart=FTransform::Identity;
    bool bActive=false,bHasPrevious=false;
    float LastTime=-1.f;
    double Previous[7]={};
    bool Initialize(UPoseableMeshComponent* Mesh,FString& Error);
    void ResetContact();
    TSharedRef<FJsonObject> Evaluate(UPoseableMeshComponent* Mesh,UEgoDropProfile* Source,
        bool bDropActive,float SourceTime,FVector SupportHint,FVector ApproachDirection,
        bool bApply,float DeltaSeconds);
};
