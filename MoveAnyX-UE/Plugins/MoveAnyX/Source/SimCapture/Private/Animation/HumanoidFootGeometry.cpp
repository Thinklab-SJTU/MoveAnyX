// Copyright (c) 2026 CityParkWithEgo. All Rights Reserved.
#include "HumanoidRig.h"
#include "Engine/SkeletalMesh.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"

namespace HumanoidRig
{
TArray<FSoleSample> BuildSkinSamples(const USkeletalMesh& Mesh, FName RegionRoot,
	TConstArrayView<FName> ExcludedRoots, const int32 SurfaceSamplesPerSection)
{
	TArray<FSoleSample> Result;
	const FSkeletalMeshRenderData* Render = Mesh.GetResourceForRendering();
	if (!Render || Render->LODRenderData.IsEmpty()) return Result;
	const FSkeletalMeshLODRenderData& LOD = Render->LODRenderData[0];
	const auto& Positions = LOD.StaticVertexBuffers.PositionVertexBuffer;
	const FSkinWeightVertexBuffer& Skin = LOD.SkinWeightVertexBuffer;
	if (!Skin.GetNeedsCPUAccess() || !Positions.GetAllowCPUAccess()) return Result;

	const FReferenceSkeleton& Ref = Mesh.GetRefSkeleton();
	const int32 Foot = Ref.FindBoneIndex(RegionRoot);
	if (Foot == INDEX_NONE) return Result;
	const auto& Local = Ref.GetRefBonePose();
	TArray<FTransform> Bind;
	TArray<bool> InRegion;
	for (int32 Bone = 0; Bone < Local.Num(); ++Bone)
	{
		const int32 Parent = Ref.GetParentIndex(Bone);
		Bind.Add(Parent == INDEX_NONE ? Local[Bone] : Local[Bone] * Bind[Parent]);
		const bool bInRegion = Bone == Foot || (Parent != INDEX_NONE && InRegion[Parent]);
		InRegion.Add(bInRegion && !ExcludedRoots.Contains(Ref.GetBoneName(Bone)));
	}
	TArray<FVector> Directions;
	for (int32 X = -1; X <= 1; ++X)
		for (int32 Y = -1; Y <= 1; ++Y)
			for (int32 Z = -1; Z <= 1; ++Z)
				if (X || Y || Z) Directions.Emplace(X, Y, Z);

	// Retain the extremes of each segment in that bone's local space so the
	// samples remain representative after the segment rotates.
	struct FExtremes
	{
		TArray<double> Projection;
		TArray<uint32> Vertices;
	};
	for (const FSkelMeshRenderSection& Section : LOD.RenderSections)
	{
		TMap<int32, FExtremes> ByBone;
		TArray<uint32> RegionVertices;
		const auto BoneIndex = [&Skin, &Section](uint32 Vertex, uint32 Influence)
		{
			const int32 Index = Skin.GetBoneIndex(Vertex, Influence);
			return Section.BoneMap.IsValidIndex(Index) ? int32(Section.BoneMap[Index]) : int32(INDEX_NONE);
		};
		for (uint32 Vertex = Section.BaseVertexIndex;
			Vertex < Section.BaseVertexIndex + Section.NumVertices; ++Vertex)
		{
			uint32 Total = 0, RegionWeight = 0, Largest = 0;
			int32 Main = INDEX_NONE;
			for (uint32 I = 0; I < Skin.GetMaxBoneInfluences(); ++I)
			{
				const uint32 Weight = Skin.GetBoneWeight(Vertex, I);
				if (!Weight) continue;
				Total += Weight;
				const int32 Bone = BoneIndex(Vertex, I);
				if (!InRegion.IsValidIndex(Bone) || !InRegion[Bone]) continue;
				RegionWeight += Weight;
				if (Weight > Largest) { Largest = Weight; Main = Bone; }
			}
			if (Main == INDEX_NONE || RegionWeight * 2 < Total) continue;
			if (SurfaceSamplesPerSection > 0) RegionVertices.Add(Vertex);
			FExtremes& Extremes = ByBone.FindOrAdd(Main);
			if (Extremes.Projection.IsEmpty())
			{
				Extremes.Projection.Init(-TNumericLimits<double>::Max(), Directions.Num());
				Extremes.Vertices.Init(Vertex, Directions.Num());
			}
			const FVector Point = Bind[Main].InverseTransformPosition(FVector(Positions.VertexPosition(Vertex)));
			for (int32 I = 0; I < Directions.Num(); ++I)
			{
				const double Value = FVector::DotProduct(Point, Directions[I]);
				if (Value > Extremes.Projection[I])
				{
					Extremes.Projection[I] = Value;
					Extremes.Vertices[I] = Vertex;
				}
			}
		}
		TSet<uint32> Unique;
		for (const auto& Entry : ByBone)
			for (const uint32 Vertex : Entry.Value.Vertices) Unique.Add(Vertex);
		const int32 Samples = FMath::Min(SurfaceSamplesPerSection, RegionVertices.Num());
		for (int32 I = 0; I < Samples; ++I)
			Unique.Add(RegionVertices[int64(I) * RegionVertices.Num() / Samples]);
		for (const uint32 Vertex : Unique)
		{
			const FVector Position(Positions.VertexPosition(Vertex));
			FSoleSample Sample;
			float Total = 0.f;
			for (uint32 I = 0; I < Skin.GetMaxBoneInfluences(); ++I)
			{
				const uint32 Weight = Skin.GetBoneWeight(Vertex, I);
				if (!Weight) continue;
				const int32 Bone = BoneIndex(Vertex, I);
				if (!Bind.IsValidIndex(Bone)) continue;
				Sample.Weights.Add({Ref.GetBoneName(Bone), Bind[Bone].InverseTransformPosition(Position), float(Weight)});
				Total += Weight;
			}
			if (Total > 0.f)
			{
				for (auto& Influence : Sample.Weights) Influence.Weight /= Total;
				Result.Add(MoveTemp(Sample));
			}
		}
	}
	return Result;
}
}
