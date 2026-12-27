#include "HumanoidRig.h"
#include "Animation/AnimNodeBase.h"
#include "Animation/BoneReference.h"

#include "Engine/SkeletalMesh.h"
#include "Components/SkeletalMeshComponent.h"
#include "Animation/AnimSequence.h"
#include "Animation/Skeleton.h"
#include "ReferenceSkeleton.h"

namespace
{
	const UHumanoidRig* GetProfile(const USkeletalMesh& Mesh)
	{
		if (const auto* Data = Mesh.GetAssetUserDataArray())
			for (const UAssetUserData* Item : *Data)
				if (const UHumanoidRig* Rig = Cast<UHumanoidRig>(Item)) return Rig;
		return nullptr;
	}

	FTransform ReferenceComponentTransform(const FReferenceSkeleton& Skeleton, int32 Index)
	{
		FTransform Result = FTransform::Identity;
		const auto& Pose = Skeleton.GetRefBonePose();
		for (; Index != INDEX_NONE; Index = Skeleton.GetParentIndex(Index))
		{
			Result *= Pose[Index];
		}
		return Result;
	}

	void LockPlanarTranslation(FTransform& Local, const FVector& Reference, const FTransform& ParentWorld)
	{
		const FVector Delta = ParentWorld.TransformVector(Local.GetTranslation() - Reference);
		Local.SetTranslation(Reference + ParentWorld.InverseTransformVector(FVector(0, 0, Delta.Z)));
	}

	bool DescendsFrom(const FReferenceSkeleton& Skeleton, int32 Bone, int32 Ancestor)
	{
		if (Bone == INDEX_NONE || Ancestor == INDEX_NONE) return false;
		for (int32 Parent = Skeleton.GetParentIndex(Bone); Parent != INDEX_NONE;
			Parent = Skeleton.GetParentIndex(Parent))
		{
			if (Parent == Ancestor) return true;
		}
		return false;
	}
}

FName HumanoidRig::SidedRole(const bool bLeft, const TCHAR* Role)
{
	return FName(*(FString(bLeft ? TEXT("left_") : TEXT("right_")) + Role));
}

FName HumanoidRig::ResolveBone(const FReferenceSkeleton& Skeleton, const FName Role,
	const UHumanoidRig* Profile)
{
	const auto Find = [&Skeleton](const FName Name)
	{
		const int32 Index = Skeleton.FindBoneIndex(Name);
		return Index == INDEX_NONE ? NAME_None : Skeleton.GetBoneName(Index);
	};
	if (Profile)
	{
		if (const FName* Binding = Profile->Bones.Find(Role)) return Find(*Binding);
	}

	// Each candidate names a landmark. Matching one role never selects the rest of the rig.
	static const TMap<FName, TArray<const TCHAR*>> LimbAliases = {
		{TEXT("hip"), {TEXT("hip_yaw_link"), TEXT("hip_pitch_link"), TEXT("thigh_yaw_link"), TEXT("thigh_roll_link"), TEXT("hip")}},
		{TEXT("knee"), {TEXT("knee_link"), TEXT("knee_pitch_link"), TEXT("shank_pitch_link"), TEXT("knee")}},
		{TEXT("ankle"), {TEXT("ankle_roll_link"), TEXT("ankle_pitch_link"), TEXT("foot_roll_link"), TEXT("foot_link"), TEXT("ankle")}},
		{TEXT("foot"), {TEXT("toe_link"), TEXT("foot"), TEXT("foot_link")}},
		{TEXT("shoulder"), {TEXT("shoulder_yaw_link"), TEXT("shoulder_roll_link"), TEXT("shoulder_pitch_link"), TEXT("shoulder")}},
		{TEXT("shoulder_base"), {TEXT("shoulder_pitch_link")}},
		{TEXT("palm"), {TEXT("hand_palm_link"), TEXT("palm_link"), TEXT("palm")}},
		{TEXT("collar"), {TEXT("collar"), TEXT("shoulder_pitch_link"), TEXT("shoulder_roll_link")}},
		{TEXT("elbow"), {TEXT("elbow_link"), TEXT("elbow_pitch_link"), TEXT("elbow")}},
		{TEXT("wrist"), {TEXT("wrist_yaw_link"), TEXT("wrist_roll_link"), TEXT("wrist_pitch_link"), TEXT("wrist")}},
	};
	static const TMap<FName, TArray<FName>> CentralAliases = {
        {TEXT("reach_torso"), {TEXT("spine1"), TEXT("torso_link"), TEXT("torso_link_rev_1_0"), TEXT("spine"), TEXT("chest")}},
		{TEXT("pelvis"), {TEXT("pelvis"), TEXT("pelvis_link"), TEXT("hips"), TEXT("mixamorig:Hips"), TEXT("base_link"), TEXT("root")}},
		{TEXT("spine1"), {TEXT("spine1"), TEXT("waist_yaw_link_rev_1_0"), TEXT("waist_yaw_link")}},
		{TEXT("spine2"), {TEXT("spine2"), TEXT("torso_link_rev_1_0"), TEXT("torso_link")}},
		{TEXT("spine3"), {TEXT("spine3"), TEXT("torso_link_rev_1_0"), TEXT("torso_link")}},
		{TEXT("neck"), {TEXT("neck"), TEXT("neck_link"), TEXT("torso_link_rev_1_0"), TEXT("torso_link")}},
		{TEXT("camera_origin"), {TEXT("camera_origin"), TEXT("d435_link")}},
		{TEXT("head"), {TEXT("head"), TEXT("head_link"), TEXT("head_pitch_link")}},
	};
	if (const auto* Names = CentralAliases.Find(Role))
	{
		for (const FName Name : *Names)
			if (const FName Bone = Find(Name); !Bone.IsNone()) return Bone;
	}
	FString Name = Role.ToString().ToLower();
	const bool bLeft = Name.RemoveFromStart(TEXT("left_"));
	if (bLeft || Name.RemoveFromStart(TEXT("right_")))
	{
		if (const auto* Names = LimbAliases.Find(FName(*Name)))
		{
			for (const TCHAR* Candidate : *Names)
				if (const FName Bone = Find(SidedRole(bLeft, Candidate)); !Bone.IsNone()) return Bone;
			if (Name == TEXT("foot")) return Find(bLeft ? TEXT("LeftFoot") : TEXT("RightFoot"));
			if (Name == TEXT("ankle")) return Find(bLeft ? TEXT("L_Ankle") : TEXT("R_Ankle"));
		}
		// A ball joint has one shoulder pivot. A serial shoulder can bind its proximal pivot separately.
		if (Name == TEXT("shoulder_base"))
			return ResolveBone(Skeleton, SidedRole(bLeft, TEXT("shoulder")), Profile);
		for (const TCHAR* Digit : {TEXT("thumb"), TEXT("index"), TEXT("middle"), TEXT("ring"), TEXT("pinky")})
		{
			for (int32 Joint = 1; Joint <= 3; ++Joint)
			{
				if (Name != FString(Digit) + FString::FromInt(Joint)) continue;
				const FString Link = FString::Printf(TEXT("hand_%s_%d_link"), Digit, Joint - 1);
				if (const FName Bone = Find(SidedRole(bLeft, *Link)); !Bone.IsNone()) return Bone;
				return Find(Role);
			}
		}
	}
	return Find(Role);
}

FName HumanoidRig::ResolveBone(const USkeletalMesh& Mesh, const FName Role)
{
	return ResolveBone(Mesh.GetRefSkeleton(), Role, GetProfile(Mesh));
}

TArray<FName> HumanoidRig::ResolveMotionRootCandidates(const USkeletalMesh& Mesh)
{
	const FReferenceSkeleton& Skeleton = Mesh.GetRefSkeleton();
	const UHumanoidRig* Profile = GetProfile(Mesh);
	if (Profile && Profile->Bones.Contains(TEXT("motion_root")))
	{
		const FName Root = ResolveBone(Skeleton, TEXT("motion_root"), Profile);
		return Root.IsNone() ? TArray<FName>() : TArray<FName>{Root};
	}

	TArray<FName> Candidates;
	if (Skeleton.GetNum() == 0) return Candidates;
	const FName Pelvis = ResolveBone(Skeleton, TEXT("pelvis"), Profile);
	const int32 PelvisIndex = Skeleton.FindBoneIndex(Pelvis);
	// Top-level bones and the chain to the pelvis can carry authored root
	// motion. End effectors and upper-body animation cannot.
	for (int32 Bone = PelvisIndex == INDEX_NONE ? 0 : PelvisIndex;
		Bone != INDEX_NONE; Bone = Skeleton.GetParentIndex(Bone))
	{
		Candidates.Insert(Skeleton.GetBoneName(Bone), 0);
	}
	return Candidates;
}

void HumanoidRig::LockHorizontalTranslation(
	FPoseContext& Output, const FName BoneName, const FTransform& ComponentWorld)
{
	const FBoneContainer& Bones = Output.Pose.GetBoneContainer();
	FBoneReference BoneRef(BoneName);
	BoneRef.Initialize(Bones);
	const FCompactPoseBoneIndex BoneIndex = BoneRef.GetCompactPoseIndex(Bones);
	if (BoneIndex == INDEX_NONE)
	{
		return;
	}
	FTransform& Local = Output.Pose[BoneIndex];
	const FVector Reference = Bones.GetRefPoseTransform(BoneIndex).GetTranslation();
	FTransform ParentWorld = FTransform::Identity;
	for (auto Parent = Bones.GetParentBoneIndex(BoneIndex); Parent != INDEX_NONE;
		Parent = Bones.GetParentBoneIndex(Parent))
	{
		ParentWorld *= Output.Pose[Parent];
	}
	ParentWorld *= ComponentWorld;
	LockPlanarTranslation(Local, Reference, ParentWorld);
}

HumanoidRig::FLeg HumanoidRig::ResolveLeg(const FReferenceSkeleton& Skeleton, const bool bLeft,
	const UHumanoidRig* Profile)
{
	const auto Resolve = [&](const TCHAR* Role) { return ResolveBone(Skeleton, SidedRole(bLeft, Role), Profile); };
	FLeg Leg{Resolve(TEXT("hip")), Resolve(TEXT("knee")), Resolve(TEXT("ankle")), Resolve(TEXT("foot"))};
	const int32 Hip = Skeleton.FindBoneIndex(Leg.Hip);
	const int32 Knee = Skeleton.FindBoneIndex(Leg.Knee);
	const int32 Ankle = Skeleton.FindBoneIndex(Leg.Ankle);
	if (!DescendsFrom(Skeleton, Knee, Hip) || !DescendsFrom(Skeleton, Ankle, Knee)) return {};
	if (!DescendsFrom(Skeleton, Skeleton.FindBoneIndex(Leg.Foot), Ankle)) Leg.Foot = Leg.Ankle;
	return Leg;
}

HumanoidRig::FLeg HumanoidRig::ResolveLeg(const USkeletalMesh& Mesh, const bool bLeft)
{
	return ResolveLeg(Mesh.GetRefSkeleton(), bLeft, GetProfile(Mesh));
}

FVector HumanoidRig::ResolveForward(const USkeletalMesh& Mesh, const FQuat& MeshToUpright)
{
	if (const UHumanoidRig* Profile = GetProfile(Mesh); Profile && !Profile->Forward.IsNearlyZero())
		return MeshToUpright.RotateVector(Profile->Forward).GetSafeNormal2D();
	const auto& Skeleton = Mesh.GetRefSkeleton();
	for (const TCHAR* Role : {TEXT("hip"), TEXT("shoulder")})
	{
		const int32 Left = Skeleton.FindBoneIndex(ResolveBone(Mesh, SidedRole(true, Role)));
		const int32 Right = Skeleton.FindBoneIndex(ResolveBone(Mesh, SidedRole(false, Role)));
		if (Left == INDEX_NONE || Right == INDEX_NONE) continue;
		const FVector Across = ReferenceComponentTransform(Skeleton, Right).GetLocation()
			- ReferenceComponentTransform(Skeleton, Left).GetLocation();
		const FVector Forward = FVector::CrossProduct(MeshToUpright.RotateVector(Across), FVector::UpVector).GetSafeNormal2D();
		if (!Forward.IsNearlyZero()) return Forward;
	}
	return FVector::ZeroVector;
}

bool HumanoidRig::SampleBoneComponent(const UAnimSequence& Sequence, const FName Bone, const double Time,
	FTransform& OutTransform)
{
	if (!Sequence.GetSkeleton()) return false;
	const FReferenceSkeleton& Skeleton = Sequence.GetSkeleton()->GetReferenceSkeleton();
	int32 Index = Skeleton.FindBoneIndex(Bone);
	if (Index == INDEX_NONE) return false;
	OutTransform = FTransform::Identity;
	for (; Index != INDEX_NONE; Index = Skeleton.GetParentIndex(Index))
	{
		FTransform Local;
		Sequence.GetBoneTransform(Local, FSkeletonPoseBoneIndex(Index), FAnimExtractContext(Time, false), false);
		OutTransform *= Local;
	}
	return true;
}

bool HumanoidRig::SampleAnchoredBoneWorld(const USkeletalMesh& Mesh, const UAnimSequence& Sequence,
	FName Bone, double Time, const FTransform& ComponentWorld, FTransform& Result, bool bConstrainBoneLengths)
{
	const auto* Skeleton = Sequence.GetSkeleton();
	if (!Skeleton || !Skeleton->IsCompatibleMesh(&Mesh, true)) return false;
	const auto& Ref = Mesh.GetRefSkeleton();
	const auto& Source = Skeleton->GetReferenceSkeleton();
	const int32 End = Ref.FindBoneIndex(Bone);
	if (End == INDEX_NONE || Source.FindBoneIndex(Bone) == INDEX_NONE) return false;
	auto Roots = ResolveMotionRootCandidates(Mesh);
	const FName Pelvis = ResolveBone(Mesh, TEXT("pelvis"));
	Roots.AddUnique(Pelvis);
	int32 Placement = bConstrainBoneLengths ? Ref.FindBoneIndex(Pelvis) : INDEX_NONE;
	TArray<int32, TInlineAllocator<8>> PlacementChain;
	for (; Placement != INDEX_NONE; Placement = Ref.GetParentIndex(Placement)) PlacementChain.Add(Placement);
	TArray<int32, TInlineAllocator<16>> Chain;
	for (int32 I = End; I != INDEX_NONE; I = Ref.GetParentIndex(I)) Chain.Add(I);
	Result = ComponentWorld;
	for (int32 I = Chain.Num() - 1; I >= 0; --I)
	{
		const int32 Joint = Chain[I];
		const FName Name = Ref.GetBoneName(Joint);
		const auto& Rest = Ref.GetRefBonePose()[Joint];
		FTransform Local = Rest;
		if (const int32 SourceJoint = Source.FindBoneIndex(Name); SourceJoint != INDEX_NONE)
			Sequence.GetBoneTransform(Local, FSkeletonPoseBoneIndex(SourceJoint), FAnimExtractContext(Time, false), false);
		if (Roots.Contains(Name)) LockPlanarTranslation(Local, Rest.GetTranslation(), Result);
		if (bConstrainBoneLengths)
		{
			Local.SetScale3D(Rest.GetScale3D());
			if (Ref.GetParentIndex(Joint) != INDEX_NONE && !PlacementChain.Contains(Joint))
				Local.SetTranslation(Rest.GetTranslation());
		}
		Result = Local * Result;
	}
	return true;
}

FVector HumanoidRig::ResolveClipForward(const USkeletalMesh& Mesh, const UAnimSequence& Sequence,
	const float StartTime, const float EndTime, const FQuat& MeshToUpright)
{
	// Retargeted clips may still be authored in another basis even when they
	// share the same reference skeleton. Measure the input clip independently.
	for (const TCHAR* Role : {TEXT("hip"), TEXT("shoulder")})
	{
		const FName Left = ResolveBone(Mesh, SidedRole(true, Role));
		const FName Right = ResolveBone(Mesh, SidedRole(false, Role));
		if (Left.IsNone() || Right.IsNone()) continue;
		FVector MeanForward = FVector::ZeroVector;
		constexpr int32 SampleCount = 7;
		for (int32 Index = 0; Index < SampleCount; ++Index)
		{
			const float Time = FMath::Clamp(FMath::Lerp(StartTime, EndTime, Index / float(SampleCount - 1)),
				0.f, Sequence.GetPlayLength());
			FTransform L, R;
			if (SampleBoneComponent(Sequence, Left, Time, L) && SampleBoneComponent(Sequence, Right, Time, R))
			{
				const FVector Across = MeshToUpright.RotateVector(R.GetLocation() - L.GetLocation());
				MeanForward += FVector::CrossProduct(Across, FVector::UpVector).GetSafeNormal2D();
			}
		}
		if (MeanForward.SizeSquared() > 1.0) return MeanForward.GetSafeNormal2D();
	}
	return ResolveForward(Mesh, MeshToUpright);
}

TOptional<FVector> HumanoidRig::ResolveSolePoint(const USkeletalMesh& Mesh, const bool bLeft, const FLeg& Leg)
{
	if (!Leg.IsValid()) return {};
	if (const UHumanoidRig* Profile = GetProfile(Mesh))
		if (const FVector* Point = Profile->SolePoints.Find(SidedRole(bLeft, TEXT("ankle")))) return *Point;
	const auto& Skeleton = Mesh.GetRefSkeleton();
	const FTransform Ankle = ReferenceComponentTransform(Skeleton, Skeleton.FindBoneIndex(Leg.Ankle));
	const auto Samples = BuildSkinSamples(Mesh, Leg.Ankle);
	if (!Samples.IsEmpty())
	{
		TArray<FTransform> Reference;
		const auto& Local = Skeleton.GetRefBonePose();
		for (int32 Index = 0; Index < Local.Num(); ++Index)
		{
			const int32 Parent = Skeleton.GetParentIndex(Index);
			Reference.Add(Parent == INDEX_NONE ? Local[Index] : Local[Index] * Reference[Parent]);
		}
		FVector Lowest = FVector(0.0, 0.0, TNumericLimits<double>::Max());
		for (const auto& Sample : Samples)
		{
			FVector Point = FVector::ZeroVector;
			for (const auto& Influence : Sample.Weights)
			{
				const int32 Index = Skeleton.FindBoneIndex(Influence.Bone);
				Point += Reference[Index].TransformPosition(Influence.Local) * Influence.Weight;
			}
			if (Point.Z < Lowest.Z) Lowest = Point;
		}
		return Ankle.InverseTransformPosition(Lowest);
	}
	if (Leg.Foot == Leg.Ankle) return {};
	const FTransform Foot = ReferenceComponentTransform(Skeleton, Skeleton.FindBoneIndex(Leg.Foot));
	return Ankle.InverseTransformPosition(Foot.GetLocation());
}

FVector HumanoidRig::FPressContact::WorldPosition(const USkeletalMeshComponent& Mesh) const
{
	FVector Point = FVector::ZeroVector;
	for (const auto& Weight : Surface.Weights)
		Point += Mesh.GetSocketTransform(Weight.Bone).TransformPosition(Weight.Local) * Weight.Weight;
	return Point;
}

bool HumanoidRig::ResolvePressContact(const USkeletalMeshComponent& Component, bool bLeft, FPressContact& Contact)
{
	Contact = {};
	const USkeletalMesh* Mesh = Component.GetSkeletalMeshAsset();
	if (!Mesh) return false;
	const auto& Ref = Mesh->GetRefSkeleton();
	const auto Role = [&](const TCHAR* Key) { return ResolveBone(*Mesh, SidedRole(bLeft, Key)); };
	const FName Wrist = Role(TEXT("wrist"));
	if (Wrist.IsNone()) return false;
	const auto Bind = [&](FName Bone) { return ReferenceComponentTransform(Ref, Ref.FindBoneIndex(Bone)); };
	const FVector WristOrigin = Bind(Wrist).GetLocation();
	const FName Tip = Role(TEXT("index_tip"));
	const FName Index1 = Role(TEXT("index1")), Index2 = Role(TEXT("index2")), Index3 = Role(TEXT("index3"));
	if (!Index1.IsNone() && !Index2.IsNone() && !Index3.IsNone()
		&& Ref.GetParentIndex(Ref.FindBoneIndex(Index3)) == Ref.FindBoneIndex(Index2)
		&& Ref.GetParentIndex(Ref.FindBoneIndex(Index2)) == Ref.FindBoneIndex(Index1))
		Contact.Distal = Index3;
	FVector TipPosition;
	if (!Tip.IsNone())
	{
		Contact.Surface.Weights.Add({Tip, FVector::ZeroVector, 1.0f});
		TipPosition = Bind(Tip).GetLocation();
	}
	else
	{
		FName Region = Wrist;
		for (FName Joint : {Index1, Index2, Index3})
			if (!Joint.IsNone()) Region = Joint;
		FVector Axis = Bind(Region).GetLocation() - WristOrigin;
		if (Axis.IsNearlyZero())
		{
			FVector Fingers, Palm;
			if (!ResolveRigidHandAxes(*Mesh, Wrist, bLeft, Fingers, Palm)) return false;
			Axis = Bind(Wrist).TransformVector(Fingers);
		}
		double Best = -TNumericLimits<double>::Max();
		for (const FSoleSample& Sample : BuildSkinSamples(*Mesh, Region))
		{
			FVector Point = FVector::ZeroVector;
			for (const auto& Weight : Sample.Weights)
				Point += Bind(Weight.Bone).TransformPosition(Weight.Local) * Weight.Weight;
			const double Along = FVector::DotProduct(Point - WristOrigin, Axis);
			if (Along <= Best) continue;
			Best = Along;
			TipPosition = Point;
			Contact.Surface = Sample;
		}
		if (Contact.Surface.Weights.IsEmpty()) return false;
	}
	Contact.WristReachCm = Component.GetComponentTransform().TransformVector(TipPosition - WristOrigin).Size();
	return Contact.WristReachCm > KINDA_SMALL_NUMBER;
}

bool HumanoidRig::ResolveRigidHandAxes(const USkeletalMesh& Mesh, const FName Wrist, const bool bLeft,
	FVector& FingerAxis, FVector& PalmAxis, FVector* OutCenterLocal)
{
	const FReferenceSkeleton& Skeleton = Mesh.GetRefSkeleton();
	const int32 WristIndex = Skeleton.FindBoneIndex(Wrist);
	const int32 ElbowIndex = Skeleton.FindBoneIndex(ResolveBone(Mesh, SidedRole(bLeft, TEXT("elbow"))));
	const int32 OtherWristIndex = Skeleton.FindBoneIndex(ResolveBone(Mesh, SidedRole(!bLeft, TEXT("wrist"))));
	if (WristIndex == INDEX_NONE || ElbowIndex == INDEX_NONE) return false;
	const FTransform WristPose = ReferenceComponentTransform(Skeleton, WristIndex);
	const FVector Forearm = -WristPose.InverseTransformPosition(
		ReferenceComponentTransform(Skeleton, ElbowIndex).GetLocation());
	FVector Center = FVector::ZeroVector;
	TArray<FVector> Points;
	for (const FSoleSample& Sample : BuildSkinSamples(Mesh, Wrist))
	{
		FVector Point = FVector::ZeroVector;
		for (const auto& Influence : Sample.Weights)
		{
			const int32 Index = Skeleton.FindBoneIndex(Influence.Bone);
			Point += ReferenceComponentTransform(Skeleton, Index).TransformPosition(Influence.Local) * Influence.Weight;
		}
		Points.Add(WristPose.InverseTransformPosition(Point));
		Center += Points.Last();
	}
	if (!Points.IsEmpty()) Center /= Points.Num();
	if (OutCenterLocal) *OutCenterLocal = Center;
	FingerAxis = Center.IsNearlyZero() ? Forearm.GetSafeNormal() : Center.GetSafeNormal();
	if (FingerAxis.IsNearlyZero()) return false;
	const auto Orthogonal = [&](const FVector& Candidate)
	{
		return (Candidate - FingerAxis * FVector::DotProduct(Candidate, FingerAxis)).GetSafeNormal();
	};
	FVector Medial = OtherWristIndex == INDEX_NONE ? FVector::ZeroVector : Orthogonal(
		WristPose.InverseTransformPosition(ReferenceComponentTransform(Skeleton, OtherWristIndex).GetLocation()));
	if (Medial.IsNearlyZero()) Medial = Orthogonal(WristPose.InverseTransformVectorNoScale(ResolveForward(Mesh)));
	if (Medial.IsNearlyZero()) Medial = Orthogonal(WristPose.InverseTransformVectorNoScale(FVector::UpVector));
	if (Medial.IsNearlyZero()) return false;
	PalmAxis = Medial;
	if (Points.Num() >= 3)
	{
		// Find the thin axis of the hand's cross-section and face its sign
		// toward the body's midline in the neutral pose.
		const FVector Across = FVector::CrossProduct(FingerAxis, Medial).GetSafeNormal();
		double XX = 0.0, YY = 0.0, XY = 0.0;
		for (const FVector& Position : Points)
		{
			const FVector Delta = Position - Center;
			const double X = FVector::DotProduct(Delta, Medial), Y = FVector::DotProduct(Delta, Across);
			XX += X * X;
			YY += Y * Y;
			XY += X * Y;
		}
		if (!FMath::IsNearlyEqual(XX, YY) || !FMath::IsNearlyZero(XY))
		{
			const double Angle = 0.5 * FMath::Atan2(2.0 * XY, XX - YY);
			PalmAxis = (-FMath::Sin(Angle) * Medial + FMath::Cos(Angle) * Across).GetSafeNormal();
			if (FVector::DotProduct(PalmAxis, Medial) < 0.0) PalmAxis *= -1.0;
		}
	}
	return true;
}
