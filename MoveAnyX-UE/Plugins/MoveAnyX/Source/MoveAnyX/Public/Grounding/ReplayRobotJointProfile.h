#pragma once
#include "CoreMinimal.h"
class UPoseableMeshComponent;
class USkeletalMesh;
class FJsonObject;
// Native G1 revolute axes and bounds, mapped into this imported skeleton.
struct FReplayRobotJointProfile {
 struct FJoint {int32 Bone=INDEX_NONE; FQuat Rest=FQuat::Identity; FVector Axis=FVector::ZeroVector; double Min=0,Max=0;};
 TWeakObjectPtr<USkeletalMesh> CachedMesh;
 FJoint Joints[2][6]; FString ProfileError;
 bool Initialize(UPoseableMeshComponent* Mesh);
};
