// Copyright (c) 2026 CityParkWithEgo. All Rights Reserved.

#include "HumanoidNavigationLibrary.h"

#include "Animation/AnimSequence.h"
#include "Components/PoseableMeshComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "GameFramework/Character.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"

namespace
{
enum class ERegion : uint8 { Body, LeftLeg, RightLeg, LeftArm, RightArm, LeftHand, RightHand, Count };

using FPolygon = TArray<FVector, TInlineAllocator<12>>;

void Clip(FPolygon& Polygon, const int32 Axis, const double Sign, const double Limit)
{
	if (Polygon.IsEmpty()) return;
	FPolygon Clipped;
	FVector A = Polygon.Last();
	double DA = Sign * A[Axis] - Limit;
	for (const FVector& B : Polygon)
	{
		const double DB = Sign * B[Axis] - Limit;
		if ((DA > 0.) != (DB > 0.))
			Clipped.Add(FMath::Lerp(A, B, DA / (DA - DB)));
		if (DB <= 0.) Clipped.Add(B);
		A = B;
		DA = DB;
	}
	Polygon = MoveTemp(Clipped);
}

void ClipAxis(FPolygon& Polygon, const int32 Axis, const double Half)
{
	Clip(Polygon, Axis, 1., Half);
	Clip(Polygon, Axis, -1., Half);
}

bool Intersects(const FPolygon& Triangle, const FVector& Half)
{
	FPolygon Clipped = Triangle;
	for (int32 Axis = 0; Axis != 3; ++Axis) ClipAxis(Clipped, Axis, Half[Axis]);
	return !Clipped.IsEmpty();
}

void FindBodyExits(TConstArrayView<FVector> Vertices, const FVector& Half,
	const FTransform& Box, TArray<FVector>& Exits)
{
	// Inset in the opposite sense: keep a small margin beyond first contact.
	const FVector Bounds = Half + FVector(0.05);
	for (int32 Axis = 0; Axis != 3; ++Axis)
	{
		TArray<FVector2D> Intervals;
		for (int32 I = 0; I + 2 < Vertices.Num(); I += 3)
		{
			FPolygon Polygon{Vertices[I], Vertices[I + 1], Vertices[I + 2]};
			for (int32 D = 0; D != 3; ++D)
				if (D != Axis) ClipAxis(Polygon, D, Bounds[D]);
			if (Polygon.IsEmpty()) continue;
			double Low = TNumericLimits<double>::Max(), High = -Low;
			for (const FVector& P : Polygon)
			{
				Low = FMath::Min(Low, P[Axis]);
				High = FMath::Max(High, P[Axis]);
			}
			Intervals.Emplace(Low - Bounds[Axis], High + Bounds[Axis]);
		}
		for (const double Sign : {1., -1.})
		{
			if (Sign < 0.)
				for (FVector2D& Range : Intervals) Range = FVector2D(-Range.Y, -Range.X);
			Intervals.Sort([](const FVector2D& A, const FVector2D& B) { return A.X < B.X; });
			double Exit = 0.;
			for (const FVector2D& Range : Intervals)
			{
				if (Range.X > Exit) break;
				if (Range.Y >= Exit) Exit = Range.Y + 0.01;
			}
			if (Exit <= 0. || Exit > 2. * Half[Axis]) continue;
			FVector Local = FVector::ZeroVector;
			Local[Axis] = Sign * Exit;
			Exits.Add(Box.TransformVectorNoScale(Local));
		}
	}
}
}

static FCarryBoxClearance MeasureCarryMeshClearance(USkinnedMeshComponent* Mesh,
	const FVector BoxCenter, const FRotator BoxRotation, const FVector BoxHalfExtent,
	const FVector LeftHandFace, const FVector RightHandFace,
	const FVector PlacementDirection, const float AllowedHandPenetrationCm, const bool bFindBodyExits,
	const double DepthResolutionCm = 0.025)
{
	FCarryBoxClearance Result;
	const USkeletalMesh* Asset = Mesh ? Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()) : nullptr;
	const FSkeletalMeshRenderData* Render = Asset ? Asset->GetResourceForRendering() : nullptr;
	if (!Render || Render->LODRenderData.IsEmpty() || BoxCenter.ContainsNaN() || BoxRotation.ContainsNaN()
		|| BoxHalfExtent.ContainsNaN() || BoxHalfExtent.GetMin() <= 0.) return Result;
	const FSkeletalMeshLODRenderData& LOD = Render->LODRenderData[0];
	const FSkinWeightVertexBuffer* Skin = Mesh->GetSkinWeightBuffer(0);
	if (!Skin || !Skin->GetDataVertexBuffer()->GetWeightData()
		|| !LOD.StaticVertexBuffers.PositionVertexBuffer.GetVertexData()
		|| !LOD.MultiSizeIndexContainer.IsIndexBufferValid()
		|| Mesh->GetComponentSpaceTransforms().Num() < Asset->GetRefBasesInvMatrix().Num()) return Result;

	const FReferenceSkeleton& Ref = Asset->GetRefSkeleton();
	TMap<int32, ERegion> Roots;
	for (const bool bLeft : {true, false})
	{
		const auto Bind = [&](FName Bone, ERegion Region)
		{
			const int32 Index = Ref.FindBoneIndex(Bone);
			if (Index != INDEX_NONE) Roots.Add(Index, Region);
		};
		Bind(HumanoidRig::ResolveLeg(*Asset, bLeft).Hip, bLeft ? ERegion::LeftLeg : ERegion::RightLeg);
		Bind(HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, TEXT("elbow"))),
			bLeft ? ERegion::LeftArm : ERegion::RightArm);
		Bind(HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, TEXT("wrist"))),
			bLeft ? ERegion::LeftHand : ERegion::RightHand);
	}
	TArray<ERegion> BoneRegions;
	for (int32 Bone = 0; Bone < Ref.GetNum(); ++Bone)
	{
		const int32 Parent = Ref.GetParentIndex(Bone);
		const ERegion* Region = Roots.Find(Bone);
		BoneRegions.Add(Region ? *Region : (Parent == INDEX_NONE ? ERegion::Body : BoneRegions[Parent]));
	}

	TArray<FMatrix44f> Matrices;
	Mesh->CacheRefToLocalMatrices(Matrices);
	TArray<FVector3f> Positions;
	USkinnedMeshComponent::ComputeSkinnedPositions(Mesh, Positions, Matrices, LOD, *Skin);
	TArray<uint32> Indices;
	LOD.MultiSizeIndexContainer.GetIndexBuffer(Indices);
	if (Positions.IsEmpty() || Indices.IsEmpty()) return Result;

	const FTransform Box(BoxRotation, BoxCenter);
	const FTransform ToBox = Mesh->GetComponentTransform().GetRelativeTransform(Box);
	TArray<FVector> Local;
	Local.Reserve(Positions.Num());
	for (const FVector3f& Point : Positions) Local.Add(ToBox.TransformPosition(FVector(Point)));
	const FVector Along = PlacementDirection.GetSafeNormal2D();
	const FVector Across = FVector::CrossProduct(FVector::UpVector, Along);
	const auto ExtentAlong = [&](const FVector& Direction)
	{
		return FVector::DotProduct(Box.InverseTransformVectorNoScale(Direction).GetAbs(), BoxHalfExtent);
	};
	const double AlongExtent = ExtentAlong(Along);
	const double AcrossExtent = ExtentAlong(Across);
	const double VerticalExtent = ExtentAlong(FVector::UpVector);
	const double Tolerance = FMath::Clamp(AllowedHandPenetrationCm, 0.f, 0.99f);
	const FVector Faces[] = {LeftHandFace, RightHandFace};
	Result.HandRetreatCm.Init(0.f, 2);
	double Depth[int32(ERegion::Count)] = {};
	TArray<FVector> BodyTriangles;
	bool bFoundSurface = false;
	for (const FSkelMeshRenderSection& Section : LOD.RenderSections)
	{
		if (Section.bDisabled || !Mesh->IsMaterialSectionShown(Section.MaterialIndex, 0)) continue;
		const auto Weights = [&](const uint32 Vertex, uint32* Counts)
		{
			for (uint32 I = 0; I < Skin->GetMaxBoneInfluences(); ++I)
			{
				const uint32 Weight = Skin->GetBoneWeight(Vertex, I);
				if (!Weight) continue;
				const int32 Slot = Skin->GetBoneIndex(Vertex, I);
				if (Section.BoneMap.IsValidIndex(Slot) && BoneRegions.IsValidIndex(Section.BoneMap[Slot]))
					Counts[int32(BoneRegions[Section.BoneMap[Slot]])] += Weight;
			}
		};
		for (uint32 I = Section.BaseIndex; I + 2 < Section.BaseIndex + 3 * Section.NumTriangles; I += 3)
		{
			if (!Indices.IsValidIndex(I + 2)) return {};
			const uint32 A = Indices[I], B = Indices[I + 1], C = Indices[I + 2];
			if (!Local.IsValidIndex(A) || !Local.IsValidIndex(B) || !Local.IsValidIndex(C)) return {};
			bFoundSurface = true;
			const FVector Min = Local[A].ComponentMin(Local[B]).ComponentMin(Local[C]);
			const FVector Max = Local[A].ComponentMax(Local[B]).ComponentMax(Local[C]);
			const bool bNear = Min.X <= BoxHalfExtent.X && Max.X >= -BoxHalfExtent.X
				&& Min.Y <= BoxHalfExtent.Y && Max.Y >= -BoxHalfExtent.Y
				&& Min.Z <= BoxHalfExtent.Z && Max.Z >= -BoxHalfExtent.Z;
			// Axis escapes need the triangles in each possible swept box,
			// including surfaces just outside the box at the current centre.
			const FVector Search = BoxHalfExtent * 3. + FVector(0.05);
			const bool bInSweep = bFindBodyExits && (Min - Search).GetMax() <= 0.
				&& (Max + Search).GetMin() >= 0.;
			if (!bNear && !bInSweep && Along.IsNearlyZero()) continue;
			uint32 Counts[int32(ERegion::Count)] = {};
			Weights(A, Counts);
			Weights(B, Counts);
			Weights(C, Counts);
			int32 Index = 0;
			for (int32 R = 1; R < int32(ERegion::Count); ++R)
				if (Counts[R] > Counts[Index]) Index = R;
			const ERegion Region = ERegion(Index);
			const FPolygon Triangle{Local[A], Local[B], Local[C]};
			if (bInSweep && Index <= int32(ERegion::RightLeg))
				BodyTriangles.Append(Triangle);
			if (bNear && Intersects(Triangle, BoxHalfExtent - FVector(Depth[Index])))
			{
				double Low = Depth[Index], High = BoxHalfExtent.GetMin();
				while (High - Low > DepthResolutionCm)
				{
					const double Mid = (Low + High) * 0.5;
					if (Intersects(Triangle, BoxHalfExtent - FVector(Mid))) Low = Mid;
					else High = Mid;
				}
				Depth[Index] = Low;
			}
			const int32 Hand = Region == ERegion::LeftHand || Region == ERegion::LeftArm ? 0
				: Region == ERegion::RightHand || Region == ERegion::RightArm ? 1 : INDEX_NONE;
			if (bNear && Hand != INDEX_NONE && !Faces[Hand].IsNearlyZero())
			{
				const int32 Axis = Faces[Hand].GetAbsMax() == FMath::Abs(Faces[Hand].X) ? 0
					: Faces[Hand].GetAbsMax() == FMath::Abs(Faces[Hand].Y) ? 1 : 2;
				const double Sign = FMath::Sign(Faces[Hand][Axis]);
				FPolygon Contact = Triangle;
				for (int32 D = 0; D != 3; ++D)
					ClipAxis(Contact, D, FMath::Max(0., BoxHalfExtent[D] - Tolerance));
				for (const FVector& Point : Contact)
					Result.HandRetreatCm[Hand] = FMath::Max(Result.HandRetreatCm[Hand],
						float(BoxHalfExtent[Axis] - Tolerance - Sign * Point[Axis] + 0.07));
			}
			if (!Along.IsNearlyZero() && (Region == ERegion::LeftLeg || Region == ERegion::RightLeg))
			{
				FPolygon Leg;
				for (const FVector& P : Triangle)
				{
					const FVector World = Box.TransformVectorNoScale(P);
					Leg.Emplace(FVector::DotProduct(World, Along), FVector::DotProduct(World, Across), World.Z);
				}
				// Reserve the footprint for the current foot/leg shape at the
				// proposed placement height, including toes beyond the ankle.
				ClipAxis(Leg, 1, AcrossExtent + 0.25);
				ClipAxis(Leg, 2, VerticalExtent + 0.25);
				for (const FVector& Point : Leg)
					Result.LowerBodyAdvanceCm = FMath::Max(Result.LowerBodyAdvanceCm,
						float(Point.X + AlongExtent + 0.25));
			}
		}
	}
	const FName Names[] = {TEXT("body"), TEXT("left_leg"), TEXT("right_leg"), TEXT("left_forearm"),
		TEXT("right_forearm"), TEXT("left_hand"), TEXT("right_hand")};
	for (int32 Region = 0; Region < int32(ERegion::Count); ++Region)
		Result.PenetrationCm.Add(Names[Region], float(Depth[Region]));
	if (!BodyTriangles.IsEmpty() && FMath::Max3(Depth[0], Depth[1], Depth[2]) > 0.02)
		FindBodyExits(BodyTriangles, BoxHalfExtent, Box, Result.BodyExitOffsetsCm);
	Result.bValid = bFoundSurface;
	return Result;
}

FCarryBoxClearance UHumanoidNavigationLibrary::MeasureCarryBoxClearance(AActor* Humanoid,
	const FVector BoxCenter, const FRotator BoxRotation, const FVector BoxHalfExtent,
	const FVector LeftHandFace, const FVector RightHandFace, const FVector PlacementDirection,
	const float AllowedHandPenetrationCm, const bool bFindBodyExits)
{
	const ACharacter* Character = Cast<ACharacter>(Humanoid);
	return MeasureCarryMeshClearance(Character ? Character->GetMesh() : nullptr, BoxCenter, BoxRotation,
		BoxHalfExtent, LeftHandFace, RightHandFace, PlacementDirection, AllowedHandPenetrationCm, bFindBodyExits);
}

FCarryBoxClearance UHumanoidNavigationLibrary::MeasureCarryContactPreview(UPoseableMeshComponent* Preview,
	const FVector BoxCenter, const FRotator BoxRotation, const FVector BoxHalfExtent)
{
	return MeasureCarryMeshClearance(Preview, BoxCenter, BoxRotation, BoxHalfExtent,
		FVector::ZeroVector, FVector::ZeroVector, FVector::ZeroVector, 0.0f, false, 0.001);
}

TMap<FName, FVector> UHumanoidNavigationLibrary::FitCarryHandToBox(AActor* Humanoid, FName WristBone,
	const bool bLeft, const FVector PalmInWrist, const FVector PalmOnBox, const FVector OutwardNormal,
	const FVector BoxHalfExtent, const FRotator WristRotationLocal, const bool bKeepPalmAnchor,
	const float MaxWristCorrectionDegrees, const FString GraspAnimation, const float GraspTimeSeconds)
{
	const ACharacter* Character = Cast<ACharacter>(Humanoid);
	const USkeletalMeshComponent* Mesh = Character ? Character->GetMesh() : nullptr;
	const USkeletalMesh* Asset = Mesh ? Mesh->GetSkeletalMeshAsset() : nullptr;
	const FVector Out = OutwardNormal.GetSafeNormal();
	if (!Asset || Out.IsNearlyZero() || PalmInWrist.ContainsNaN() || PalmOnBox.ContainsNaN()
		|| WristRotationLocal.ContainsNaN() || !FMath::IsFinite(MaxWristCorrectionDegrees)
		|| BoxHalfExtent.GetMin() <= 0.) return {};
	FVector Fingers, Palm;
	if (!HumanoidRig::ResolveRigidHandAxes(*Asset, WristBone, bLeft, Fingers, Palm)) return {};
	TArray<FVector> Skin;
	TArray<bool> OnPalmBone;
	const UAnimSequence* Clip = GraspAnimation.IsEmpty() ? nullptr : LoadObject<UAnimSequence>(nullptr, *GraspAnimation);
	const FTransform ComponentWorld = Mesh->GetComponentTransform();
	FTransform ClipWrist;
	if (Clip && (!FMath::IsFinite(GraspTimeSeconds) || !Clip->GetSkeleton()
		|| !Clip->GetSkeleton()->IsCompatibleMesh(Asset, true)
		|| !HumanoidRig::SampleBoneComponent(*Clip, WristBone, GraspTimeSeconds, ClipWrist)))
		Clip = nullptr;
	const FTransform LiveWrist = Mesh->GetSocketTransform(WristBone);
	const FTransform Wrist = Clip ? ClipWrist * ComponentWorld : LiveWrist;
	const auto GraspBone = [&](const FName Name)
	{
		FTransform Sample;
		if (Clip && HumanoidRig::SampleBoneComponent(*Clip, Name, GraspTimeSeconds, Sample))
			return Sample * ComponentWorld;
		return Mesh->GetSocketTransform(Name).GetRelativeTransform(LiveWrist) * Wrist;
	};
	const FName PalmBone = HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, TEXT("palm")));
	TMap<FName, FTransform> Bones;
	for (const auto& Sample : HumanoidRig::BuildSkinSamples(*Asset, WristBone, {}, 320))
	{
		FVector World = FVector::ZeroVector;
		double PalmWeight = 0.0;
		for (const auto& Influence : Sample.Weights)
		{
			FTransform* Bone = Bones.Find(Influence.Bone);
			if (!Bone) Bone = &Bones.Add(Influence.Bone, GraspBone(Influence.Bone));
			World += Bone->TransformPosition(Influence.Local) * Influence.Weight;
			if (Influence.Bone == WristBone || Influence.Bone == PalmBone)
				PalmWeight += Influence.Weight;
		}
		Skin.Add(Wrist.InverseTransformPositionNoScale(World) - PalmInWrist);
		OnPalmBone.Add(PalmWeight >= 0.5);
	}
	if (Skin.IsEmpty()) return {};

	const FQuat Reference = WristRotationLocal.Quaternion();
	const double Plane = FVector::DotProduct(Out.GetAbs(), BoxHalfExtent);
	if (!bKeepPalmAnchor && MaxWristCorrectionDegrees <= 120.0f)
	{
		// Keep the wrist close to the animated gesture and fit the proximal hand
		// against the authored box face. A closest fingertip alone scores poorly.
		const FVector AbsNormal = Out.GetAbs();
		int32 NormalAxis = 0;
		if (AbsNormal.Y > AbsNormal[NormalAxis]) NormalAxis = 1;
		if (AbsNormal.Z > AbsNormal[NormalAxis]) NormalAxis = 2;
		const int32 U = (NormalAxis + 1) % 3;
		const int32 V = (NormalAxis + 2) % 3;
		TArray<FVector> Offsets;
		const FVector AcrossPalm = FVector::CrossProduct(Fingers, Palm).GetSafeNormal();
		TArray<FVector2D> PalmCoordinates;
		double Knuckle = 0.0;
		for (const TCHAR* Role : {TEXT("index1"), TEXT("middle1"), TEXT("ring1"), TEXT("pinky1")})
		{
			const FName Bone = HumanoidRig::ResolveBone(*Asset, HumanoidRig::SidedRole(bLeft, Role));
			if (Bone.IsNone() || Bone == WristBone) continue;
			const FVector Local = Wrist.InverseTransformPositionNoScale(GraspBone(Bone).GetLocation());
			Knuckle = FMath::Max(Knuckle, FVector::DotProduct(Local, Fingers));
		}
		double HandStart = TNumericLimits<double>::Max(), HandEnd = -HandStart;
		for (const FVector& Point : Skin)
		{
			const FVector Local = Point + PalmInWrist;
			PalmCoordinates.Emplace(FVector::DotProduct(Local, Fingers), FVector::DotProduct(Local, AcrossPalm));
			HandStart = FMath::Min(HandStart, PalmCoordinates.Last().X);
			HandEnd = FMath::Max(HandEnd, PalmCoordinates.Last().X);
			Offsets.Add(Reference.RotateVector(Point));
		}
		const double HandLength = HandEnd - HandStart;
		// Some rigs bind the first digit joint at a metacarpal origin near
		// the wrist. In that case the skinned hand extent bounds the palm.
		const double PalmEnd = FMath::Clamp(Knuckle, HandStart + 0.50 * HandLength,
			HandStart + 0.75 * HandLength);
		const double PalmStart = HandStart + 0.10 * HandLength;
		TArray<bool> OnPalm;
		int32 PalmCount = 0;
		FVector2D PatchMin(TNumericLimits<double>::Max()), PatchMax(-TNumericLimits<double>::Max());
		for (int32 I = 0; I < Skin.Num(); ++I)
		{
			const bool bPalm = PalmCoordinates[I].X >= PalmStart
				&& PalmCoordinates[I].X <= PalmEnd + (OnPalmBone[I] ? 0.10 * HandLength : 0.0);
			OnPalm.Add(bPalm);
			if (!bPalm) continue;
			++PalmCount;
			PatchMin.X = FMath::Min(PatchMin.X, PalmCoordinates[I].X);
			PatchMin.Y = FMath::Min(PatchMin.Y, PalmCoordinates[I].Y);
			PatchMax.X = FMath::Max(PatchMax.X, PalmCoordinates[I].X);
			PatchMax.Y = FMath::Max(PatchMax.Y, PalmCoordinates[I].Y);
		}
		struct FPalmContact
		{
			double Closest = TNumericLimits<double>::Max();
			double Gap = TNumericLimits<double>::Max();
			double Coverage = 0.0;
			double Span = 0.0;
			int32 Count = 0;
		};
		const auto Measure = [&](const FVector& Center)
		{
			FPalmContact Result;
			FVector2D Low(TNumericLimits<double>::Max()), High(-TNumericLimits<double>::Max());
			for (int32 I = 0; I < Offsets.Num(); ++I)
			{
				const FVector Point = Center + Offsets[I];
				if (FMath::Abs(Point[U]) > BoxHalfExtent[U] || FMath::Abs(Point[V]) > BoxHalfExtent[V])
					continue;
				const double Gap = FVector::DotProduct(Point, Out) - Plane;
				Result.Closest = FMath::Min(Result.Closest, Gap);
				if (!OnPalm[I]) continue;
				Result.Gap = FMath::Min(Result.Gap, Gap);
				if (Gap < -0.85 || Gap > 1.0) continue;
				++Result.Count;
				Low.X = FMath::Min(Low.X, PalmCoordinates[I].X);
				Low.Y = FMath::Min(Low.Y, PalmCoordinates[I].Y);
				High.X = FMath::Max(High.X, PalmCoordinates[I].X);
				High.Y = FMath::Max(High.Y, PalmCoordinates[I].Y);
			}
			Result.Coverage = double(Result.Count) / FMath::Max(1, PalmCount);
			if (Result.Count >= 3)
				Result.Span = FMath::Min((High.X - Low.X) / FMath::Max(1., PatchMax.X - PatchMin.X),
					(High.Y - Low.Y) / FMath::Max(1., PatchMax.Y - PatchMin.Y));
			return Result;
		};
		const FPalmContact Observed = Measure(PalmOnBox);
		const double Search = FMath::Min(3.5, HandLength * 0.25);
		FVector BestPoint = PalmOnBox;
		FQuat BestRotation = Reference;
		double BestScore = -TNumericLimits<double>::Max();
		bool bBestBroad = false;
		const auto FitPose = [&](const FQuat& Pose, const double RotationCost)
		{
			FVector PalmCenterOffset = FVector::ZeroVector;
			for (int32 I = 0; I < Offsets.Num(); ++I)
			{
				Offsets[I] = Pose.RotateVector(Skin[I]);
				if (OnPalm[I]) PalmCenterOffset += Offsets[I];
			}
			PalmCenterOffset /= FMath::Max(PalmCount, 1);
			FVector FaceCenter = PalmOnBox;
			for (const int32 Axis : {U, V})
			{
				// A landmark may lie at a corner while most of its palm is
				// outside the contact face. Keep the palm center on that face.
				const double Limit = BoxHalfExtent[Axis] - FMath::Min(Search, BoxHalfExtent[Axis] * 0.25);
				FaceCenter[Axis] = FMath::Clamp(
					PalmOnBox[Axis] + PalmCenterOffset[Axis], -Limit, Limit) - PalmCenterOffset[Axis];
			}
			for (const double AlongU : {-Search, 0.0, Search})
			{
				for (const double AlongV : {-Search, 0.0, Search})
				{
					FVector Center = FaceCenter;
					Center[U] += AlongU;
					Center[V] += AlongV;
					const double Closest = Measure(Center).Closest;
					if (Closest == TNumericLimits<double>::Max()) continue;
					for (const double Compression : {0.50, 0.78})
					{
						const FVector Fitted = Center - (Closest + Compression) * Out;
						const FPalmContact Contact = Measure(Fitted);
						const bool bBroad = Contact.Count >= 3 && Contact.Span >= 0.15;
						const double Score = (bBroad ? 1.0 : 0.0) + Contact.Coverage + 0.6 * Contact.Span
							- 0.002 * FVector::DistSquared(Fitted, PalmOnBox) - RotationCost;
						if (Score <= BestScore) continue;
						BestScore = Score;
						BestPoint = Fitted;
						BestRotation = Pose;
						bBestBroad = bBroad;
					}
				}
			}
		};
		FitPose(Reference, 0.0);
		if (MaxWristCorrectionDegrees > 0.0f)
		{
			const double InitialBudget = FMath::Min(90.0, double(MaxWristCorrectionDegrees));
			const FQuat PlaneAligned =
				FQuat::FindBetweenNormals(Reference.RotateVector(Palm), -Out) * Reference;
			const double AlignmentDegrees = FMath::RadiansToDegrees(Reference.AngularDistance(PlaneAligned));
			if (AlignmentDegrees > UE_SMALL_NUMBER)
			{
				for (const double Fraction : {0.25, 0.5, 0.75, 1.0})
				{
					const double Degrees = Fraction * FMath::Min(InitialBudget, AlignmentDegrees);
					FitPose(FQuat::Slerp(Reference, PlaneAligned, Degrees / AlignmentDegrees), 0.003 * Degrees);
				}
			}
			for (const double Twist : {-60.0, -30.0, 30.0, 60.0})
			{
				const FQuat Candidate = FQuat(Out, FMath::DegreesToRadians(Twist)) * PlaneAligned;
				const double Angle = FMath::RadiansToDegrees(Reference.AngularDistance(Candidate));
				const double Degrees = FMath::Min(Angle, InitialBudget);
				if (Angle > UE_SMALL_NUMBER)
					FitPose(FQuat::Slerp(Reference, Candidate, Degrees / Angle), 0.003 * Degrees);
			}
			for (const FVector Axis : {Fingers, AcrossPalm})
			{
				if (Axis.IsNearlyZero()) continue;
				for (const double Fraction : {-1.0, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.0})
				{
					const double Degrees = InitialBudget * Fraction;
					FitPose(Reference * FQuat(Axis, FMath::DegreesToRadians(Degrees)),
						0.003 * FMath::Abs(Degrees));
				}
			}
			// Refine the contact using combined tilts around the selected box
			// face. Single-axis candidates miss diagonal palm and finger poses.
			FVector AlongU = FVector::ZeroVector, AlongV = FVector::ZeroVector;
			AlongU[U] = 1.0;
			AlongV[V] = 1.0;
			for (const double Step : {15.0, 7.5, 3.75})
			{
				const FQuat Origin = BestRotation;
				for (const FVector Axis : {AlongU, AlongV, Out})
				{
					for (const double Sign : {-1.0, 1.0})
					{
						const FQuat Candidate = FQuat(Axis, FMath::DegreesToRadians(Sign * Step)) * Origin;
						const double Degrees = FMath::RadiansToDegrees(Reference.AngularDistance(Candidate));
						if (Degrees <= InitialBudget) FitPose(Candidate, 0.003 * Degrees);
					}
				}
			}
			if (!bBestBroad)
			{
				// A fingertip-only solution calls for a wider search around the
				// box-face normal before contact is acquired.
				for (int32 Roll = -150; Roll <= 180; Roll += 30)
				{
					const FQuat AroundFace = FQuat(Out, FMath::DegreesToRadians(double(Roll))) * PlaneAligned;
					for (const double Tilt : {-25.0, 0.0, 25.0})
					{
						for (const FVector Axis : {AlongU, AlongV})
						{
							const FQuat Candidate = FQuat(Axis, FMath::DegreesToRadians(Tilt)) * AroundFace;
							const double Angle = FMath::RadiansToDegrees(Reference.AngularDistance(Candidate));
							const double Degrees = FMath::Min(Angle, double(MaxWristCorrectionDegrees));
							if (Angle > UE_SMALL_NUMBER)
								FitPose(FQuat::Slerp(Reference, Candidate, Degrees / Angle), 0.003 * Degrees);
						}
					}
				}
			}
		}
		for (int32 I = 0; I < Offsets.Num(); ++I) Offsets[I] = BestRotation.RotateVector(Skin[I]);
		const FPalmContact Fitted = Measure(BestPoint);
		const FRotator Rotation = BestRotation.Rotator();
		TMap<FName, FVector> Result{{TEXT("palm"), BestPoint},
			{TEXT("rotation"), FVector(Rotation.Roll, Rotation.Pitch, Rotation.Yaw)}};
		Result.Add(TEXT("observed_palm_span"), FVector(Observed.Span, Observed.Count, PalmCount));
		Result.Add(TEXT("fitted_palm_span"), FVector(Fitted.Span, Fitted.Count, PalmCount));
		if (Observed.Gap < TNumericLimits<double>::Max())
		{
			Result.Add(TEXT("observed_palm_contact"), FVector(
				Observed.Gap, Observed.Coverage, PalmCount));
		}
		return Result;
	}
	const FQuat Aligned = FQuat::FindBetweenNormals(Reference.RotateVector(Palm), -Out) * Reference;
	const double MaxCorrection = FMath::DegreesToRadians(
		double(FMath::Clamp(MaxWristCorrectionDegrees, 0.f, 180.f)));
	const double AlignmentAngle = Reference.AngularDistance(Aligned);
	const double AlignmentFraction = AlignmentAngle > UE_SMALL_NUMBER
		? FMath::Min(1., MaxCorrection / AlignmentAngle) : 0.;
	FQuat Chosen = Reference;
	double Best = TNumericLimits<double>::Max();
	double Retreat = 0.;
	const auto Consider = [&](const FQuat& Pose)
	{
		if (Reference.AngularDistance(Pose) > MaxCorrection + UE_SMALL_NUMBER) return;
		double Inset = 0.;
		for (const FVector& Point : Skin)
		{
			const FVector P = PalmOnBox + Pose.RotateVector(Point);
			const FVector Tangent = P - FVector::DotProduct(P, Out) * Out;
			if ((Tangent.GetAbs() - BoxHalfExtent).GetMax() > 0.) continue;
			Inset = FMath::Max(Inset, Plane - FVector::DotProduct(P, Out) - 0.20);
		}
		// Prefer the authored wrist, unless a small turn keeps the palm near
		// the surface without letting the digits pass through it.
		const double Cost = (bKeepPalmAnchor ? 100. : 1.) * FMath::Square(Inset)
			+ 4. * Reference.AngularDistance(Pose);
		if (Cost >= Best) return;
		Best = Cost;
		Chosen = Pose;
		Retreat = Inset;
	};
	for (const float Alpha : {0.f, 0.25f, 0.5f, 0.75f, 1.f})
		Consider(FQuat::Slerp(Reference, Aligned, Alpha * AlignmentFraction));
	if (bKeepPalmAnchor && Retreat > 0.45)
	{
		const FVector T = FVector::CrossProduct(Out, Aligned.RotateVector(Fingers)).GetSafeNormal();
		const FVector B = FVector::CrossProduct(Out, T);
		for (const FVector Axis : {T, B})
			for (const double Degrees : {-20., -10., 10., 20.})
				Consider(FQuat(Axis, FMath::DegreesToRadians(Degrees)) * Reference);
	}
	const FRotator Rotation = Chosen.Rotator();
	return {{TEXT("palm"), PalmOnBox + Out * (bKeepPalmAnchor ? 0. : Retreat)},
		{TEXT("rotation"), FVector(Rotation.Roll, Rotation.Pitch, Rotation.Yaw)}};
}
