// Copyright (c) 2026 CityParkWithEgo. All Rights Reserved.

#include "HumanoidNavigationLibrary.h"

#include "Components/PoseableMeshComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "GameFramework/Character.h"
#include "Serialization/JsonWriter.h"

FString UHumanoidNavigationLibrary::ExportCarryContactRig(AActor* Humanoid,
	FName LeftWrist, FName RightWrist)
{
	const ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMesh* Asset = Character ? Character->GetMesh()->GetSkeletalMeshAsset() : nullptr;
	if (!Asset) return {};
	const FReferenceSkeleton& Ref = Asset->GetRefSkeleton();
	const UHumanoidRig* Profile = Asset->GetAssetUserData<UHumanoidRig>();
	const TArray<FTransform>& BindLocal = Ref.GetRefBonePose();
	TArray<FTransform> Bind;
	FString Json;
	auto Writer = TJsonWriterFactory<TCHAR, TCondensedJsonPrintPolicy<TCHAR>>::Create(&Json);
	const auto Vector = [&](const FVector& V)
	{
		Writer->WriteArrayStart();
		Writer->WriteValue(V.X);
		Writer->WriteValue(V.Y);
		Writer->WriteValue(V.Z);
		Writer->WriteArrayEnd();
	};
	Writer->WriteObjectStart();
	Writer->WriteArrayStart(TEXT("bones"));
	for (int32 Index = 0; Index < Ref.GetNum(); ++Index)
	{
		const int32 Parent = Ref.GetParentIndex(Index);
		Bind.Add(Parent == INDEX_NONE ? BindLocal[Index] : BindLocal[Index] * Bind[Parent]);
		Writer->WriteArrayStart();
		Writer->WriteValue(Ref.GetBoneName(Index).ToString());
		Writer->WriteValue(Parent);
		Writer->WriteArrayEnd();
	}
	Writer->WriteArrayEnd();
	for (const bool bLeft : {true, false})
	{
		const FName Wrist = bLeft ? LeftWrist : RightWrist;
		const int32 WristIndex = Ref.FindBoneIndex(Wrist);
		const int32 IndexMcp = Ref.FindBoneIndex(HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, TEXT("index1"))));
		const int32 MiddleMcp = Ref.FindBoneIndex(HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, TEXT("middle1"))));
		FVector Fingers, Palm;
		if (WristIndex == INDEX_NONE) return {};
		double PalmLength = 0.0;
		if (IndexMcp != INDEX_NONE && MiddleMcp != INDEX_NONE)
		{
			const FTransform& WristBind = Bind[WristIndex];
			const FVector Index = WristBind.InverseTransformPosition(Bind[IndexMcp].GetLocation());
			const FVector Middle = WristBind.InverseTransformPosition(Bind[MiddleMcp].GetLocation());
			const FVector KnuckleMidpoint = (Index + Middle) * 0.5;
			Fingers = KnuckleMidpoint.GetSafeNormal();
			Palm = FVector::CrossProduct(Fingers, Index - Middle).GetSafeNormal() * (bLeft ? -1.0 : 1.0);
			if (!Palm.IsNearlyZero()) PalmLength = KnuckleMidpoint.Size();
		}
		if (PalmLength <= 0.0 && !HumanoidRig::ResolveRigidHandAxes(*Asset, Wrist, bLeft, Fingers, Palm))
			return {};
		Writer->WriteObjectStart(bLeft ? TEXT("left") : TEXT("right"));
		Writer->WriteValue(TEXT("wrist"), WristIndex);
		if (PalmLength > 0.0)
		{
			Writer->WriteValue(TEXT("palm_length_cm"), PalmLength);
			Writer->WriteArrayStart(TEXT("palm_mcp"));
			Writer->WriteValue(IndexMcp);
			Writer->WriteValue(MiddleMcp);
			Writer->WriteArrayEnd();
		}
		Writer->WriteArrayStart(TEXT("axes"));
		Vector(Fingers);
		Vector(Palm);
		Writer->WriteArrayEnd();
		Writer->WriteArrayStart(TEXT("hinges"));
		const FVector Inward = Bind[WristIndex].TransformVectorNoScale(Palm);
		TSet<int32> Used;
		for (const TCHAR* Digit : {TEXT("thumb"), TEXT("index"), TEXT("middle"), TEXT("ring"), TEXT("pinky")})
		{
			for (int32 Joint = 1; Joint <= 3; ++Joint)
			{
				const FName Role = HumanoidRig::SidedRole(bLeft, *FString::Printf(TEXT("%s%d"), Digit, Joint));
				const int32 Bone = Ref.FindBoneIndex(HumanoidRig::ResolveBone(*Asset, Role));
				if (Bone <= WristIndex || Used.Contains(Bone)) continue;
				const int32 Parent = Ref.GetParentIndex(Bone);
				const FName NextRole = HumanoidRig::SidedRole(bLeft, *FString::Printf(TEXT("%s%d"), Digit, Joint + 1));
				const int32 Next = Joint < 3 ? Ref.FindBoneIndex(HumanoidRig::ResolveBone(*Asset, NextRole)) : INDEX_NONE;
				const FVector Direction = Next != INDEX_NONE && Next != Bone
					? Bind[Next].GetLocation() - Bind[Bone].GetLocation()
					: Bind[Bone].GetLocation() - Bind[Parent].GetLocation();
				const FVector* Axis = Profile ? Profile->HingeFlexionAxes.Find(Role) : nullptr;
				const FVector Flex = Axis ? Axis->GetSafeNormal() : Bind[Parent].InverseTransformVectorNoScale(
					FVector::CrossProduct(Direction, Inward).GetSafeNormal());
				if (Flex.IsNearlyZero()) continue;
				Used.Add(Bone);
				const FVector2D* Limits = Profile ? Profile->HingeFlexionDegrees.Find(Role) : nullptr;
				const FQuat Neutral = BindLocal[Bone].GetRotation();
				Writer->WriteArrayStart();
				Writer->WriteValue(Bone);
				Vector(Flex);
				Writer->WriteValue(Limits ? Limits->X : 0.0);
				Writer->WriteValue(Limits ? Limits->Y : 90.0);
				Writer->WriteValue(Limits != nullptr);
				Writer->WriteArrayStart();
				Writer->WriteValue(Neutral.X);
				Writer->WriteValue(Neutral.Y);
				Writer->WriteValue(Neutral.Z);
				Writer->WriteValue(Neutral.W);
				Writer->WriteArrayEnd();
				Writer->WriteArrayEnd();
			}
		}
		Writer->WriteArrayEnd();
		const FName PalmBone = HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, TEXT("palm")));
		Writer->WriteArrayStart(TEXT("samples"));
		for (const auto& Sample : HumanoidRig::BuildSkinSamples(*Asset, Wrist, {}, 280))
		{
			FVector Position = FVector::ZeroVector;
			double PalmWeight = 0.0;
			for (const auto& Weight : Sample.Weights)
			{
				Position += Bind[Ref.FindBoneIndex(Weight.Bone)].TransformPosition(Weight.Local) * Weight.Weight;
				if (Weight.Bone == Wrist || Weight.Bone == PalmBone) PalmWeight += Weight.Weight;
			}
			Writer->WriteArrayStart();
			Vector(Bind[WristIndex].InverseTransformPosition(Position));
			Writer->WriteValue(PalmWeight);
			Writer->WriteArrayStart();
			for (const auto& Weight : Sample.Weights)
			{
				Writer->WriteArrayStart();
				Writer->WriteValue(Ref.FindBoneIndex(Weight.Bone));
				Vector(Weight.Local);
				Writer->WriteValue(Weight.Weight);
				Writer->WriteArrayEnd();
			}
			Writer->WriteArrayEnd();
			Writer->WriteArrayEnd();
		}
		Writer->WriteArrayEnd();
		Writer->WriteObjectEnd();
	}
	Writer->WriteObjectEnd();
	Writer->Close();
	return Json;
}

TArray<FTransform> UHumanoidNavigationLibrary::ReadCarryContactPose(AActor* Humanoid)
{
	const ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = Character ? Character->GetMesh()
		: (Humanoid ? Humanoid->FindComponentByClass<USkeletalMeshComponent>() : nullptr);
	if (!Mesh) return {};
	TArray<FTransform> Pose = Mesh->GetBoneSpaceTransforms();
	Pose.Add(Mesh->GetComponentTransform());
	return Pose;
}

UPoseableMeshComponent* UHumanoidNavigationLibrary::CreateCarryContactPreview(AActor* Humanoid)
{
	ACharacter* Character = Cast<ACharacter>(Humanoid);
	USkeletalMeshComponent* Mesh = Character ? Character->GetMesh() : nullptr;
	if (!Mesh || !Mesh->GetSkeletalMeshAsset()) return nullptr;
	auto* Preview = NewObject<UPoseableMeshComponent>(Character);
	Character->AddInstanceComponent(Preview);
	Preview->SetSkinnedAssetAndUpdate(Mesh->GetSkeletalMeshAsset());
	for (int32 Index = 0; Index < Mesh->GetNumMaterials(); ++Index)
		Preview->SetMaterial(Index, Mesh->GetMaterial(Index));
	Preview->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	Preview->RegisterComponent();
	Preview->SetWorldTransform(Mesh->GetComponentTransform());
	Preview->CopyPoseFromSkeletalComponent(Mesh);
	Mesh->VisibilityBasedAnimTickOption = EVisibilityBasedAnimTickOption::AlwaysTickPoseAndRefreshBones;
	Mesh->SetVisibility(false);
	return Preview;
}

bool UHumanoidNavigationLibrary::SetCarryContactPreviewPose(UPoseableMeshComponent* Preview,
	const TArray<FTransform>& Pose)
{
	if (!IsValid(Preview) || Pose.Num() != Preview->BoneSpaceTransforms.Num() + 1) return false;
	Preview->SetWorldTransform(Pose.Last());
	for (int32 Index = 0; Index + 1 < Pose.Num(); ++Index)
		Preview->BoneSpaceTransforms[Index] = Pose[Index];
	Preview->MarkRefreshTransformDirty();
	Preview->RefreshBoneTransforms();
	return true;
}
