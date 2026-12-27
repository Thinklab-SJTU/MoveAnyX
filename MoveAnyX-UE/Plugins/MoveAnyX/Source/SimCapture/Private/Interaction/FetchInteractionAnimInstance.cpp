// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#include "FetchInteractionAnimInstance.h"
#include "HumanoidRig.h"
#include "Engine/SkeletalMesh.h"
#include "Components/SkeletalMeshComponent.h"

namespace
{
	struct FFetchAnimProxy : public FHumanoidInteractionAnimInstanceProxy
	{
		explicit FFetchAnimProxy(UAnimInstance* Instance)
			: FHumanoidInteractionAnimInstanceProxy(Instance) {}
		FPoseSnapshot Hold;
		bool bEnabled = false;
		TSet<FName> ArmBones;
		virtual void PreUpdate(UAnimInstance* Instance, float Delta) override
		{
			FHumanoidInteractionAnimInstanceProxy::PreUpdate(Instance, Delta);
			if (const auto* Fetch = Cast<UFetchInteractionAnimInstance>(Instance))
			{
				bEnabled = Fetch->bHoldArm;
				ArmBones = Fetch->HoldingArmBones;
				Hold = Fetch->HoldingPose;
			}
		}
		virtual bool Evaluate(FPoseContext& Output) override
		{
			const bool Result = FHumanoidInteractionAnimInstanceProxy::Evaluate(Output);
			if (!bEnabled || !Hold.bIsValid) return Result;
			const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
			for (int32 I = 0; I < Hold.BoneNames.Num(); ++I)
			{
				if (!ArmBones.Contains(Hold.BoneNames[I])) continue;
				FBoneReference Bone(Hold.BoneNames[I]);
				Bone.Initialize(Bones);
				const FCompactPoseBoneIndex Index = Bone.GetCompactPoseIndex(Bones);
				if (Index != INDEX_NONE && Hold.LocalTransforms.IsValidIndex(I))
					Output.Pose[Index].SetRotation(Hold.LocalTransforms[I].GetRotation());
			}
			return true;
		}
	};
}

UFetchInteractionAnimInstance::UFetchInteractionAnimInstance()
{
	SetInteractionHandMask(false, true);
}

FAnimInstanceProxy* UFetchInteractionAnimInstance::CreateAnimInstanceProxy()
{
	return new FFetchAnimProxy(this);
}

void UFetchInteractionAnimInstance::CaptureHoldingArm(bool bLeft)
{
	bHoldArm = false;
	HoldingArmBones.Reset();
	auto* Mesh = GetSkelMeshComponent();
	auto* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	if (!Asset) return;
	const auto& Ref = Asset->GetRefSkeleton();
	const int32 Wrist = Ref.FindBoneIndex(HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, TEXT("wrist"))));
	const auto ArmAncestor = [&](const TCHAR* Role)
	{
		const int32 Index = Ref.FindBoneIndex(HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, Role)));
		return Index != INDEX_NONE && Wrist != INDEX_NONE && Ref.BoneIsChildOf(Wrist, Index) ? Index : INDEX_NONE;
	};
	int32 Base = ArmAncestor(TEXT("collar"));
	if (Base == INDEX_NONE) Base = ArmAncestor(TEXT("shoulder_base"));
	if (Base == INDEX_NONE) return;
	for (int32 I = Wrist; I != INDEX_NONE; I = Ref.GetParentIndex(I))
	{
		HoldingArmBones.Add(Ref.GetBoneName(I));
		if (I == Base) break;
	}
	for (int32 I = Wrist + 1; I < Ref.GetNum(); ++I)
		if (Ref.BoneIsChildOf(I, Wrist)) HoldingArmBones.Add(Ref.GetBoneName(I));
	Mesh->SnapshotPose(HoldingPose);
	bHoldArm = HoldingPose.bIsValid;
}

void UFetchInteractionAnimInstance::ClearHoldingArm()
{
	bHoldArm = false;
}
