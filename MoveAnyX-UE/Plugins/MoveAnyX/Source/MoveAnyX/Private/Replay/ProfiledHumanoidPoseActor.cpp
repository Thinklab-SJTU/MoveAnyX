// Copyright (c) 2026 CityparkWithEgo. All Rights Reserved.

#include "ProfiledHumanoidPoseActor.h"

#include "Components/PoseableMeshComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "HumanoidRig.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"

AProfiledHumanoidPoseActor::AProfiledHumanoidPoseActor()
{
    PrimaryActorTick.bCanEverTick = false;
    PoseMesh = CreateDefaultSubobject<UPoseableMeshComponent>(TEXT("PoseMesh"));
    SetRootComponent(PoseMesh);
    PoseMesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    PoseMesh->SetGenerateOverlapEvents(false);
    PoseMesh->SetVisibility(false);
}

bool AProfiledHumanoidPoseActor::Fail(const TCHAR* Message)
{
    LastError = Message;
    return false;
}

bool AProfiledHumanoidPoseActor::BindSkeleton(
    USkeletalMeshComponent* Reference, const TArray<FName>& BoneNames)
{
    USkeletalMesh* Asset = IsValid(Reference) ? Reference->GetSkeletalMeshAsset() : nullptr;
    if (!IsValid(Asset) || BoneNames.IsEmpty())
    {
        return Fail(TEXT("Pose binding requires a skeletal mesh and bone names"));
    }

    const FReferenceSkeleton& Skeleton = Asset->GetRefSkeleton();
    TArray<int32> Indices;
    TSet<int32> Seen;
    for (FName Name : BoneNames)
    {
        const int32 Index = Skeleton.FindBoneIndex(Name);
        if (Index == INDEX_NONE || Seen.Contains(Index))
        {
            LastError = FString::Printf(TEXT("Unknown or duplicate pose bone: %s"), *Name.ToString());
            return false;
        }
        Seen.Add(Index);
        Indices.Add(Index);
    }

    PoseMesh->SetSkinnedAssetAndUpdate(Asset);
    PoseMesh->EmptyOverrideMaterials();
    for (int32 Index = 0; Index < Reference->GetNumMaterials(); ++Index)
    {
        PoseMesh->SetMaterial(Index, Reference->GetMaterial(Index));
    }
    PoseMesh->SetVisibility(false);
    BoneIndices = MoveTemp(Indices);
    LastError.Reset();
    return true;
}

FString AProfiledHumanoidPoseActor::GetBindSurfaceSamples() const
{
    return ReadBindSurfaceSamples(nullptr);
}

FString AProfiledHumanoidPoseActor::GetBindAnatomicalSurfaceSamples(const TArray<FName>& WristNames) const
{
    return WristNames.Num()==2?ReadBindSurfaceSamples(&WristNames):TEXT("[]");
}

FString AProfiledHumanoidPoseActor::ReadBindSurfaceSamples(const TArray<FName>* WristNames) const
{
    const USkeletalMesh* Asset=Cast<USkeletalMesh>(PoseMesh->GetSkinnedAsset());
    const auto* Data=PoseMesh->GetSkeletalMeshRenderData();
    const auto* Weights=PoseMesh->GetSkinWeightBuffer(0);
    if (!Asset || !Data || Data->LODRenderData.IsEmpty() || !Weights) return TEXT("[]");
    const auto& Lod=Data->LODRenderData[0];
    TArray<int32> Owners;
    const auto& Ref=Asset->GetRefSkeleton();
    TArray<int32> Anatomy;
    Anatomy.SetNumZeroed(Ref.GetNum());
    if(WristNames)
    {
        for(int32 Side=0;Side<2;++Side)
        {
            const bool bLeft=Side==0;
            for(const FName Bone:{(*WristNames)[Side],
                HumanoidRig::ResolveBone(*Asset,HumanoidRig::SidedRole(bLeft,TEXT("palm")))})
            {
                const int32 Index=Ref.FindBoneIndex(Bone);
                if(Index!=INDEX_NONE)Anatomy[Index]=1;
            }
            for(const TCHAR* Digit:{TEXT("thumb1"),TEXT("index1"),TEXT("middle1"),TEXT("ring1"),TEXT("pinky1")})
            {
                const int32 Index=Ref.FindBoneIndex(HumanoidRig::ResolveBone(
                    *Asset,HumanoidRig::SidedRole(bLeft,Digit)));
                if(Index!=INDEX_NONE)Anatomy[Index]=FCString::Strcmp(Digit,TEXT("thumb1"))==0?2:3;
            }
        }
        for(int32 Bone=1;Bone<Ref.GetNum();++Bone)
        {
            const int32 Parent=Ref.GetParentIndex(Bone);
            if(Parent!=INDEX_NONE&&Anatomy[Bone]==0&&Anatomy[Parent]>=2)Anatomy[Bone]=Anatomy[Parent];
        }
    }
    for(int32 Bone=0;Bone<Ref.GetNum();++Bone)
    {
        int32 Slot=BoneIndices.IndexOfByKey(Bone);
        const int32 Parent=Ref.GetParentIndex(Bone);
        if(Slot==INDEX_NONE && Parent!=INDEX_NONE) Slot=Owners[Parent];
        Owners.Add(Slot);
    }
    TArray<TSet<FIntVector>> Cells;
    const int32 NumRegions=WristNames?4:1;
    Cells.SetNum(BoneIndices.Num()*NumRegions);
    FString Result=TEXT("[");
    for(const auto& Section:Lod.RenderSections)
        for(uint32 Vertex=Section.BaseVertexIndex;Vertex<Section.BaseVertexIndex+Section.NumVertices;++Vertex)
        {
            int32 SurfaceSlot=INDEX_NONE,Best=0,Region=0,Total=0,DigitWeight=0;
            for(uint32 Inf=0;Inf<Weights->GetMaxBoneInfluences();++Inf)
            {
                const int32 Weight=Weights->GetBoneWeight(Vertex,Inf);
                if(Weight<=0)continue;
                const int32 Mapped=Weights->GetBoneIndex(Vertex,Inf);
                if(Section.BoneMap.IsValidIndex(Mapped))
                {
                    const int32 Bone=Section.BoneMap[Mapped];
                    Total+=Weight;
                    if(Anatomy[Bone]>=2)DigitWeight+=Weight;
                    if(Weight>Best)
                    {
                        SurfaceSlot=Owners[Bone];
                        Region=Anatomy[Bone];
                        Best=Weight;
                    }
                }
            }
            if(SurfaceSlot==INDEX_NONE)continue;
            const FVector3f P=Lod.StaticVertexBuffers.PositionVertexBuffer.VertexPosition(Vertex);
            const FIntVector Cell(FMath::FloorToInt(P.X/1.0f),FMath::FloorToInt(P.Y/1.0f),FMath::FloorToInt(P.Z/1.0f));
            if(Region==1&&DigitWeight*8>Total)Region=3;
            auto& RegionCells=Cells[SurfaceSlot*NumRegions+Region];
            if(RegionCells.Contains(Cell))continue;
            RegionCells.Add(Cell);
            if(Result.Len()>1)Result+=TEXT(",");
            Result+=WristNames?FString::Printf(TEXT("[%d,%.5f,%.5f,%.5f,%d]"),SurfaceSlot,P.X,P.Y,P.Z,Region)
                :FString::Printf(TEXT("[%d,%.5f,%.5f,%.5f]"),SurfaceSlot,P.X,P.Y,P.Z);
        }
    return Result+TEXT("]");
}

FString AProfiledHumanoidPoseActor::GetBindPalmAxes(const TArray<FName>& WristNames) const
{
    const USkeletalMesh* Asset=Cast<USkeletalMesh>(PoseMesh->GetSkinnedAsset());
    if(!Asset||WristNames.Num()!=2)return TEXT("[]");
    const FReferenceSkeleton& Ref=Asset->GetRefSkeleton();
    FString Result=TEXT("[");
    for(int32 Side=0;Side<2;++Side)
    {
        FVector Fingers,Normal;
        if(!HumanoidRig::ResolveRigidHandAxes(*Asset,WristNames[Side],Side==0,Fingers,Normal))
            return TEXT("[]");
        FQuat Rotation=FQuat::Identity;
        for(int32 Bone=Ref.FindBoneIndex(WristNames[Side]);Bone!=INDEX_NONE;Bone=Ref.GetParentIndex(Bone))
            Rotation=(Ref.GetRefBonePose()[Bone].GetRotation()*Rotation).GetNormalized();
        Fingers=Rotation.RotateVector(Fingers);
        Normal=Rotation.RotateVector(Normal);
        if(Side>0)Result+=TEXT(",");
        Result+=FString::Printf(TEXT("[[%.9f,%.9f,%.9f],[%.9f,%.9f,%.9f]]"),
            Fingers.X,Fingers.Y,Fingers.Z,Normal.X,Normal.Y,Normal.Z);
    }
    return Result+TEXT("]");
}

bool AProfiledHumanoidPoseActor::ApplyPose(
    const FTransform& MeshTransform, const TArray<FTransform>& LocalBones)
{
    if (BoneIndices.IsEmpty() || LocalBones.Num() != BoneIndices.Num())
    {
        return Fail(TEXT("Pose size does not match the bound skeleton"));
    }
    if (!MeshTransform.IsValid())
    {
        return Fail(TEXT("Invalid pose mesh transform"));
    }
    for (int32 Index = 0; Index < LocalBones.Num(); ++Index)
    {
        if (!LocalBones[Index].IsValid() || !PoseMesh->BoneSpaceTransforms.IsValidIndex(BoneIndices[Index]))
        {
            return Fail(TEXT("Invalid parent-local bone transform"));
        }
    }

    SetActorTransform(MeshTransform, false, nullptr, ETeleportType::TeleportPhysics);
    for (int32 Index = 0; Index < LocalBones.Num(); ++Index)
    {
        PoseMesh->BoneSpaceTransforms[BoneIndices[Index]] = LocalBones[Index];
    }
    PoseMesh->MarkRefreshTransformDirty();
    PoseMesh->RefreshBoneTransforms();
    PoseMesh->SetVisibility(true);
    LastError.Reset();
    return true;
}
