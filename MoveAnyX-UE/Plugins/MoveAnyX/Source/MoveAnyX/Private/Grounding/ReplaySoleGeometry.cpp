#include "ReplaySoleGeometry.h"
#include "HumanoidRig.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/World.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"
#include "Dom/JsonObject.h"

bool FReplaySoleGeometry::Prepare(UPoseableMeshComponent* Mesh, FString& Error)
{
    auto* Asset = Mesh ? Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()) : nullptr;
    if (Asset && CachedMesh.Get() == Asset) return true;
    const auto* Render = Asset ? Asset->GetResourceForRendering() : nullptr;
    if (!Render || Render->LODRenderData.IsEmpty())
    {
        Error = TEXT("Foot contact requires skeletal render data");
        return false;
    }
    const auto& LOD = Render->LODRenderData[0];
    const auto& Skin = LOD.SkinWeightVertexBuffer;
    const auto& Positions = LOD.StaticVertexBuffers.PositionVertexBuffer;
    if (!Skin.GetNeedsCPUAccess() || !Positions.GetAllowCPUAccess())
    {
        Error = TEXT("Foot contact requires CPU-readable skin weights and positions");
        return false;
    }
    const FReferenceSkeleton& Ref = Asset->GetRefSkeleton();
    const FVector Forward = HumanoidRig::ResolveForward(*Asset);
    FFoot Resolved[2];
    for (int32 Side = 0; Side < 2; ++Side)
    {
        auto& Foot = Resolved[Side];
        Foot.Ankle = HumanoidRig::ResolveLeg(*Asset, Side == 0).Ankle;
        const int32 Ankle = Ref.FindBoneIndex(Foot.Ankle);
        if (Ankle == INDEX_NONE)
        {
            Error = Side == 0 ? TEXT("Missing left ankle role") : TEXT("Missing right ankle role");
            return false;
        }
        const auto& ReferencePose = Ref.GetRefBonePose();
        FTransform ReferenceAnkle = ReferencePose[Ankle];
        for (int32 Parent = Ref.GetParentIndex(Ankle); Parent != INDEX_NONE; Parent = Ref.GetParentIndex(Parent))
            ReferenceAnkle = ReferenceAnkle * ReferencePose[Parent];
        Foot.LocalUp = ReferenceAnkle.GetRotation().UnrotateVector(FVector::UpVector);
        TBitArray<> InFoot(false, Ref.GetNum());
        for (int32 Bone = Ankle; Bone < Ref.GetNum(); ++Bone)
        {
            const int32 Parent = Ref.GetParentIndex(Bone);
            InFoot[Bone] = Bone == Ankle || (Parent != INDEX_NONE && InFoot[Parent]);
        }
        for (const auto& Section : LOD.RenderSections)
        {
            for (uint32 V = Section.BaseVertexIndex; V < Section.BaseVertexIndex + Section.NumVertices; ++V)
            {
                uint32 Total = 0, InRegion = 0;
                for (uint32 I = 0; I < Skin.GetMaxBoneInfluences(); ++I)
                {
                    const uint32 Weight = Skin.GetBoneWeight(V, I);
                    if (!Weight) continue;
                    Total += Weight;
                    const int32 LocalBone = Skin.GetBoneIndex(V, I);
                    if (Section.BoneMap.IsValidIndex(LocalBone) && InFoot[Section.BoneMap[LocalBone]])
                        InRegion += Weight;
                }
                if (Total && 2 * InRegion >= Total) Foot.Vertices.Add(V);
            }
        }
        if (Foot.Vertices.IsEmpty())
        {
            Error = FString::Printf(TEXT("No skin vertices belong to ankle %s"), *Foot.Ankle.ToString());
            return false;
        }
        // Material regions stay attached to the same shoe as its heading changes.
        auto Along = [&](int32 V) { return FVector::DotProduct(FVector(Positions.VertexPosition(V)), Forward); };
        double Rear = Along(Foot.Vertices[0]), Front = Rear;
        for (int32 V : Foot.Vertices)
        {
            Rear = FMath::Min(Rear, Along(V));
            Front = FMath::Max(Front, Along(V));
        }
        if (Front - Rear > UE_SMALL_NUMBER)
            for (int32 V : Foot.Vertices)
            {
                const double Fraction = (Along(V) - Rear) / (Front - Rear);
                if (Fraction <= .25) Foot.Heel.Add(V);
                if (Fraction >= .75) Foot.Toe.Add(V);
            }
    }
    Feet[0] = MoveTemp(Resolved[0]);
    Feet[1] = MoveTemp(Resolved[1]);
    CachedMesh = Asset;
    return true;
}

FReplaySoleGeometry::FContact FReplaySoleGeometry::Measure(UPoseableMeshComponent* Mesh, int32 Side) const
{
    FContact Result;
    auto& LOD = CachedMesh->GetResourceForRendering()->LODRenderData[0];
    TArray<FMatrix44f> Matrices;
    Mesh->CacheRefToLocalMatrices(Matrices);
    for (int32 V : Feet[Side].Vertices)
    {
        const FVector World = Mesh->GetComponentTransform().TransformPosition(FVector(
            USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh, V, LOD, LOD.SkinWeightVertexBuffer, Matrices)));
        if (Result.Vertex == INDEX_NONE || World.Z < Result.Sole.Z)
        {
            Result.Vertex = V;
            Result.Sole = World;
        }
    }
    FHitResult Hit;
    FCollisionQueryParams Query(SCENE_QUERY_STAT(ReplayFootGround), true, Mesh->GetOwner());
    Result.bValid = Mesh->GetWorld()->LineTraceSingleByChannel(Hit, Result.Sole + FVector(0,0,50),
        Result.Sole - FVector(0,0,100), ECC_Visibility, Query) && Hit.ImpactNormal.Z > .7;
    if (Result.bValid)
    {
        Result.Floor = Hit.ImpactPoint;
        Result.Normal = Hit.ImpactNormal;
        Result.Gap = Result.Sole.Z - Result.Floor.Z;
    }
    return Result;
}

void FReplaySoleGeometry::ReportSoleEnds(UPoseableMeshComponent* Mesh, int32 Side,
    const FContact& Contact, FJsonObject& Result) const
{
    if (!Contact.bValid) return;
    auto& LOD = CachedMesh->GetResourceForRendering()->LODRenderData[0];
    TArray<FMatrix44f> Matrices;
    Mesh->CacheRefToLocalMatrices(Matrices);
    auto Report = [&](const TCHAR* Key, const TArray<int32>& Region)
    {
        if (Region.IsEmpty()) return;
        double Minimum = TNumericLimits<double>::Max();
        for (int32 V : Region)
        {
            const FVector World = Mesh->GetComponentTransform().TransformPosition(FVector(
                USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh, V, LOD, LOD.SkinWeightVertexBuffer, Matrices)));
            Minimum = FMath::Min(Minimum, FVector::DotProduct(World - Contact.Floor, Contact.Normal));
        }
        Result.SetNumberField(Key, Minimum);
    };
    Report(TEXT("heel_gap_cm"), Feet[Side].Heel);
    Report(TEXT("toe_gap_cm"), Feet[Side].Toe);
}

TSharedRef<FJsonObject> FReplaySoleGeometry::Read(UPoseableMeshComponent* Mesh)
{
    auto Result = MakeShared<FJsonObject>();
    FString Error;
    if (!Prepare(Mesh, Error))
    {
        Result->SetStringField(TEXT("error"), Error);
        return Result;
    }
    TArray<TSharedPtr<FJsonValue>> Measurements;
    for (int32 Side = 0; Side < 2; ++Side)
    {
        const auto Contact = Measure(Mesh, Side);
        auto Foot = MakeShared<FJsonObject>();
        Foot->SetStringField(TEXT("side"), Side == 0 ? TEXT("left") : TEXT("right"));
        Foot->SetStringField(TEXT("ankle"), Feet[Side].Ankle.ToString());
        Foot->SetNumberField(TEXT("vertex_count"), Feet[Side].Vertices.Num());
        Foot->SetNumberField(TEXT("lowest_vertex"), Contact.Vertex);
        Foot->SetBoolField(TEXT("floor_hit"), Contact.bValid);
        if (Contact.bValid) Foot->SetNumberField(TEXT("gap_cm"), Contact.Gap);
        ReportSoleEnds(Mesh, Side, Contact, *Foot);
        Measurements.Add(MakeShared<FJsonValueObject>(Foot));
    }
    Result->SetArrayField(TEXT("feet"), Measurements);
    return Result;
}
