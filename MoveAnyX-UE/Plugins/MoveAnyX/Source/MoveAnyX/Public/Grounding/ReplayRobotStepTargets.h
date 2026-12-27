#pragma once
#include "CoreMinimal.h"
#include "ReplayRobotBodyIK.h"

// Explicit swing trajectories and immutable stance targets for G1 only.
// A preview is transactional: neither the displayed pose nor solver history
// changes. The route controller must slow down or choose another landing if
// a candidate cannot preserve native joints, sole clearance and both hands.
struct FReplayRobotStepTargets
{
    TWeakObjectPtr<USkeletalMesh> CachedMesh;
    FReplayRobotBodyIK Solver;
    TArray<FReplayRobotBodyIK> PreviewStack;
    TArray<FVector> Sole[2];
    FQuat Reference[2];
    bool Initialize(UPoseableMeshComponent* Mesh);
    TSharedRef<FJsonObject> Profile(UPoseableMeshComponent* Mesh);
    TSharedRef<FJsonObject> Solve(UPoseableMeshComponent* Mesh,
        const FTransform Goals[2], bool bApply, float DeltaSeconds);
};
