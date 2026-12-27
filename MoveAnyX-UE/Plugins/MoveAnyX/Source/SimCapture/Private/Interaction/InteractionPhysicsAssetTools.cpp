// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.
#include "InteractionPhysicsAssetTools.h"
#include "HumanoidRig.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/SkeletalBodySetup.h"

namespace
{
	bool HasWristHull(const UPhysicsAsset& Asset, FName Wrist)
	{
		const int32 I = Asset.FindBodyIndex(Wrist);
		return Asset.SkeletalBodySetups.IsValidIndex(I) && Asset.SkeletalBodySetups[I]
			&& !Asset.SkeletalBodySetups[I]->AggGeom.ConvexElems.IsEmpty();
	}

	bool BuildHandBodies(UPhysicsAsset& Asset, const USkeletalMesh& Mesh, FName Wrist)
	{
		const FReferenceSkeleton& Ref = Mesh.GetRefSkeleton();
		const int32 Root = Ref.FindBoneIndex(Wrist);
		TMap<int32, TArray<FVector>> Points;
		for (const auto& Sample : HumanoidRig::BuildSkinSamples(Mesh, Wrist))
		{
			const HumanoidRig::FSoleSample::FWeight* Main = nullptr;
			for (const auto& Weight : Sample.Weights)
			{
				const int32 Index = Ref.FindBoneIndex(Weight.Bone);
				if ((Index == Root || (Index != INDEX_NONE && Ref.BoneIsChildOf(Index, Root)))
					&& (!Main || Weight.Weight > Main->Weight)) Main = &Weight;
			}
			if (Main) Points.FindOrAdd(Ref.FindBoneIndex(Main->Bone)).AddUnique(Main->Local);
		}
		// Some rigs skin the palm to a rigid link immediately past the wrist.
		// Bind the nearest populated segment to the wrist for the grip joint;
		// retain every other segment's own bone and animated transform.
		int32 Palm = INDEX_NONE, Depth = MAX_int32;
		for (const auto& Entry : Points)
		{
			const int32 D = Entry.Key == Root ? 0 : Ref.GetDepthBetweenBones(Entry.Key, Root);
			if (Entry.Value.Num() >= 4 && (D < Depth || (D == Depth && Entry.Key < Palm)))
			{
				Palm = Entry.Key;
				Depth = D;
			}
		}
		if (Palm == INDEX_NONE) return false;
		for (const auto& Entry : Points)
		{
			if (Entry.Value.Num() < 4) continue;
			const int32 Binding = Entry.Key == Palm ? Root : Entry.Key;
			FKConvexElem Hull;
			Hull.VertexData = Entry.Value;
			if (Binding != Entry.Key)
			{
				const FTransform ToWrist = Ref.GetBoneAbsoluteTransform(Entry.Key)
					.GetRelativeTransform(Ref.GetBoneAbsoluteTransform(Binding));
				for (FVector& V : Hull.VertexData) V = ToWrist.TransformPosition(V);
			}
			Hull.UpdateElemBox();
			USkeletalBodySetup* Body = NewObject<USkeletalBodySetup>(&Asset);
			Body->BoneName = Ref.GetBoneName(Binding);
			Body->PhysicsType = PhysType_Kinematic;
			Body->CollisionTraceFlag = CTF_UseSimpleAsComplex;
			Body->AggGeom.ConvexElems.Add(MoveTemp(Hull));
			Body->CreatePhysicsMeshes();
			if (!Body->AggGeom.ConvexElems[0].GetChaosConvexMesh())
			{
				if (Binding == Root) return false;
				continue;
			}
			Asset.SkeletalBodySetups.Add(Body);
		}
		return true;
	}
}

UPhysicsAsset* UInteractionPhysicsAssetTools::ResolveHandCollision(
	USkeletalMeshComponent& Component, FName LeftWrist, FName RightWrist)
{
	const USkeletalMesh* Mesh = Component.GetSkeletalMeshAsset();
	if (!Mesh || LeftWrist == RightWrist || Component.GetBoneIndex(LeftWrist) == INDEX_NONE
		|| Component.GetBoneIndex(RightWrist) == INDEX_NONE) return nullptr;
	UPhysicsAsset* Assigned = Component.GetPhysicsAsset();
	if (Assigned && HasWristHull(*Assigned, LeftWrist) && HasWristHull(*Assigned, RightWrist)) return Assigned;
	UPhysicsAsset* Asset = NewObject<UPhysicsAsset>(&Component, NAME_None, RF_Transient);
	if (!BuildHandBodies(*Asset, *Mesh, LeftWrist) || !BuildHandBodies(*Asset, *Mesh, RightWrist)) return nullptr;
	Asset->UpdateBodySetupIndexMap();
	Asset->UpdateBoundsBodiesArray();
	return Asset;
}

#if WITH_EDITOR
#include "MeshUtilitiesEngine.h"
#include "MeshUtilitiesCommon.h"
#include "PhysicsAssetUtils.h"
#include "Rendering/SkeletalMeshRenderData.h"

bool UInteractionPhysicsAssetTools::RegenerateFinePhysicsAsset(
	UPhysicsAsset* Asset, USkeletalMesh* Mesh, FString& OutReport)
{
	if (!Asset || !Mesh)
	{
		OutReport = TEXT("Physics Asset and Skeletal Mesh are required");
		return false;
	}
	const FSkeletalMeshRenderData* RenderData = Mesh->GetResourceForRendering();
	if (!RenderData || RenderData->LODRenderData.IsEmpty())
	{
		OutReport = TEXT("Skeletal Mesh has no rendered LOD");
		return false;
	}
	const FSkeletalMeshLODRenderData& LOD = RenderData->LODRenderData[0];
	const bool bPositionsCPU = LOD.StaticVertexBuffers.PositionVertexBuffer.GetAllowCPUAccess();
	const bool bTangentsCPU = LOD.StaticVertexBuffers.StaticMeshVertexBuffer.GetAllowCPUAccess();
	const bool bWeightsCPU = LOD.SkinWeightVertexBuffer.GetNeedsCPUAccess();
	if (!bPositionsCPU || !bTangentsCPU || !bWeightsCPU)
	{
		OutReport = FString::Printf(TEXT("LOD0 CPU data missing: vertices=%u positions=%d tangents=%d weights=%d"),
			LOD.GetNumVertices(), bPositionsCPU, bTangentsCPU, bWeightsCPU);
		return false;
	}
	TArray<FBoneVertInfo> BoneVerts;
	FMeshUtilitiesEngine::CalcBoneVertInfos(Mesh, BoneVerts, true, 0);
	if (BoneVerts.Num() != Mesh->GetRefSkeleton().GetRawBoneNum())
	{
		OutReport = FString::Printf(TEXT("Bone vertex extraction failed: %d bones"), BoneVerts.Num());
		return false;
	}
	Asset->Modify();
	Asset->SkeletalBodySetups.Empty();
	Asset->ConstraintSetup.Empty();
	Asset->CollisionDisableTable.Empty();

	FPhysAssetCreateParams Params;
	Params.MinBoneSize = 1.0f;
	Params.MinWeldSize = 0.0f;
	Params.GeomType = EFG_SingleConvexHull;
	Params.VertWeight = EVW_DominantWeight;
	Params.bAlwaysUseVertices = true;
	Params.bIncludeChildBones = false;
	Params.bBodyForAll = true;
	Params.bCreateConstraints = true;
	Params.bDisableCollisionsByDefault = true;
	Params.MaxHullVerts = 32;

	FText Error;
	if (!FPhysicsAssetUtils::CreateFromSkeletalMesh(
		Asset, Mesh, Params, Error, false, false))
	{
		OutReport = Error.ToString();
		return false;
	}
	int32 FilledBodies = 0;
	int32 EmptyBodies = 0;
	for (const TObjectPtr<USkeletalBodySetup>& Setup : Asset->SkeletalBodySetups)
	{
		if (!Setup)
		{
			continue;
		}
		const int32 BoneIndex = Mesh->GetRefSkeleton().FindBoneIndex(Setup->BoneName);
		if (!BoneVerts.IsValidIndex(BoneIndex) || BoneVerts[BoneIndex].Positions.Num() < 4)
		{
			++EmptyBodies;
			continue;
		}
		// The stock convex generator depends on triangles assigned to each bone.
		// SMPL-X skinning can have vertices but no wholly owned triangles.  Build
		// each hull directly from the actual mesh vertices in bone local space.
		FKConvexElem Convex;
		const TArray<FVector3f>& Positions = BoneVerts[BoneIndex].Positions;
		const int32 Stride = FMath::Max(1, FMath::DivideAndRoundUp(Positions.Num(), 256));
		for (int32 Index = 0; Index < Positions.Num(); Index += Stride)
		{
			Convex.VertexData.Add(FVector(Positions[Index]));
		}
		Convex.UpdateElemBox();
		Setup->AggGeom.ConvexElems.Reset();
		Setup->AggGeom.ConvexElems.Add(MoveTemp(Convex));
		Setup->InvalidatePhysicsData();
		Setup->CreatePhysicsMeshes();
		++FilledBodies;
	}
	TArray<FString> Names;
	int32 ConvexCount = 0;
	int32 CapsuleCount = 0;
	int32 BoxCount = 0;
	int32 SphereCount = 0;
	for (const TObjectPtr<USkeletalBodySetup>& Setup : Asset->SkeletalBodySetups)
	{
		if (Setup)
		{
			Names.Add(Setup->BoneName.ToString());
			ConvexCount += Setup->AggGeom.ConvexElems.Num();
			CapsuleCount += Setup->AggGeom.SphylElems.Num();
			BoxCount += Setup->AggGeom.BoxElems.Num();
			SphereCount += Setup->AggGeom.SphereElems.Num();
		}
	}
	OutReport = FString::Printf(
		TEXT("LOD0 vertices=%u; %d bodies, filled=%d empty=%d; convex=%d capsule=%d box=%d sphere=%d; bones: %s"),
		LOD.GetNumVertices(), Names.Num(), FilledBodies, EmptyBodies, ConvexCount, CapsuleCount, BoxCount, SphereCount,
		*FString::Join(Names, TEXT(", ")));
	Asset->MarkPackageDirty();
	return true;
}
#endif
