#include "ReplayRobotStepTargets.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/World.h"
#include "Dom/JsonObject.h"
#include "Rendering/SkeletalMeshLODRenderData.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"

bool FReplayRobotStepTargets::Initialize(UPoseableMeshComponent* Mesh)
{
    auto* Asset=Mesh?Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()):nullptr;
    if(!Asset || !Solver.Initialize(Mesh))return false;
    if(CachedMesh.Get()==Asset)return !Sole[0].IsEmpty()&&!Sole[1].IsEmpty();
    auto* Render=Asset->GetResourceForRendering();
    if(!Render||Render->LODRenderData.IsEmpty())return false;
    auto& LOD=Render->LODRenderData[0];
    if(!LOD.SkinWeightVertexBuffer.GetNeedsCPUAccess()||!LOD.StaticVertexBuffers.PositionVertexBuffer.GetAllowCPUAccess())return false;
    const auto& Ref=Asset->GetRefSkeleton();const auto& Rest=Ref.GetRefBonePose();
    TArray<FMatrix44f> Matrices;Mesh->CacheRefToLocalMatrices(Matrices);
    for(int32 Side=0;Side<2;++Side)
    {
        Sole[Side].Empty();const int32 Ankle=Solver.Chains[Side].Joints.Last().Bone;
        const FTransform T=Mesh->GetSocketTransform(Mesh->GetBoneName(Ankle),RTS_World);
        Reference[Side]=Rest[Mesh->GetBoneIndex(TEXT("pelvis"))].GetRotation();
        for(const auto& J:Solver.Chains[Side].Joints)Reference[Side]=(Reference[Side]*J.Rest).GetNormalized();
        TArray<FVector> Surface;
        for(const auto& Section:LOD.RenderSections)for(uint32 V=Section.BaseVertexIndex;V<Section.BaseVertexIndex+Section.NumVertices;++V)
        {
            uint32 Total=0,Weight=0;
            for(uint32 I=0;I<LOD.SkinWeightVertexBuffer.GetMaxBoneInfluences();++I)
            {
                const uint32 W=LOD.SkinWeightVertexBuffer.GetBoneWeight(V,I);Total+=W;if(!W)continue;
                const int32 B=Section.BoneMap[LOD.SkinWeightVertexBuffer.GetBoneIndex(V,I)];
                int32 Parent=B;while(Parent!=INDEX_NONE&&Parent!=Ankle)Parent=Ref.GetParentIndex(Parent);
                if(Parent==Ankle)Weight+=W;
            }
            if(!Total||Weight*2<Total)continue;
            const FVector P=Mesh->GetComponentTransform().TransformPosition(FVector(USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh,V,LOD,LOD.SkinWeightVertexBuffer,Matrices)));
            Surface.Add(T.GetRotation().UnrotateVector(P-T.GetLocation()));
        }
        TSet<int32> Selected;
        for(double X:{-1.,-.5,0.,.5,1.})for(double Y:{-1.,-.5,0.,.5,1.})
        {
            const FVector Direction=Reference[Side].UnrotateVector(FVector(X,Y,1.));
            int32 Index=INDEX_NONE;double Low=TNumericLimits<double>::Max();
            for(int32 I=0;I<Surface.Num();++I){const double D=FVector::DotProduct(Surface[I],Direction);if(D<Low){Low=D;Index=I;}}
            if(Index!=INDEX_NONE&&!Selected.Contains(Index)){Selected.Add(Index);Sole[Side].Add(Surface[Index]);}
        }
    }
    CachedMesh=Asset;Solver.bStepTrajectory=true;
    return !Sole[0].IsEmpty()&&!Sole[1].IsEmpty();
}

TSharedRef<FJsonObject> FReplayRobotStepTargets::Profile(UPoseableMeshComponent* Mesh)
{
    auto Out=MakeShared<FJsonObject>();Out->SetBoolField(TEXT("valid"),Initialize(Mesh));
    TArray<TSharedPtr<FJsonValue>> Feet;
    for(int32 I=0;I<2;++I)
    {
        auto Foot=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> Q,Points;
        for(double V:{Reference[I].X,Reference[I].Y,Reference[I].Z,Reference[I].W})Q.Add(MakeShared<FJsonValueNumber>(V));
        for(const FVector& P:Sole[I]){TArray<TSharedPtr<FJsonValue>> A;for(double V:{P.X,P.Y,P.Z})A.Add(MakeShared<FJsonValueNumber>(V));Points.Add(MakeShared<FJsonValueArray>(A));}
        Foot->SetArrayField(TEXT("reference_xyzw"),Q);Foot->SetArrayField(TEXT("sole_points_cm"),Points);Feet.Add(MakeShared<FJsonValueObject>(Foot));
    }
    Out->SetArrayField(TEXT("feet"),Feet);return Out;
}

TSharedRef<FJsonObject> FReplayRobotStepTargets::Solve(UPoseableMeshComponent* Mesh,
    const FTransform Goals[2],bool bApply,float DeltaSeconds)
{
    auto Out=MakeShared<FJsonObject>();Out->SetBoolField(TEXT("accepted"),false);
    if(!Initialize(Mesh)){Out->SetStringField(TEXT("error"),TEXT("G1 step geometry unavailable"));return Out;}
    const auto Original=Mesh->BoneSpaceTransforms;
    FReplayRobotBodyIK Trial=Solver;Trial.bStepTrajectory=true;
    // Endpoint screening is timeless. Full candidate trajectories are then
    // evaluated sequentially inside an isolated solver transaction.
    if(!bApply){Trial.bHasPrevious=false;DeltaSeconds=.1f;}
    FVector XY[2],Floors[2],Normals[2];float Z[2],MinSoleOffsets[2];FQuat Rot[2];bool Track[2]={true,true};
    for(int32 I=0;I<2;++I)
    {
        const auto Raw=Mesh->GetSocketTransform(Mesh->GetBoneName(Solver.Chains[I].Joints.Last().Bone),RTS_World);
        const FVector D=Goals[I].GetLocation()-Raw.GetLocation();XY[I]=FVector(D.X,D.Y,0);Z[I]=MinSoleOffsets[I]=D.Z;Rot[I]=Goals[I].GetRotation();
        FHitResult Hit;FCollisionQueryParams Query(SCENE_QUERY_STAT(G1StepTargetFloor),true,Mesh->GetOwner());
        if(!Mesh->GetWorld()->LineTraceSingleByChannel(Hit,Goals[I].GetLocation()+FVector(0,0,40),Goals[I].GetLocation()-FVector(0,0,100),ECC_Visibility,Query)||Hit.ImpactNormal.Z<.85)
        {Out->SetStringField(TEXT("error"),TEXT("No walkable floor under candidate"));return Out;}
        Floors[I]=Hit.ImpactPoint;Normals[I]=Hit.ImpactNormal;
    }
    auto Solve=Trial.Solve(Mesh,Z,MinSoleOffsets,DeltaSeconds,XY,Rot,Sole,Floors,Normals,Track);
    bool Accepted=Solve->GetBoolField(TEXT("applied"));
    if(Accepted)for(const auto& V:Solve->GetArrayField(TEXT("feet")))
    {
        auto F=V->AsObject();Accepted=Accepted&&F->GetNumberField(TEXT("target_residual_cm"))<=.15&&F->GetNumberField(TEXT("orientation_error_degrees"))<=.3&&F->GetNumberField(TEXT("minimum_support_vertex_gap_cm"))>=-.03;
    }
    Out->SetObjectField(TEXT("solve"),Solve);Out->SetBoolField(TEXT("accepted"),Accepted);Out->SetBoolField(TEXT("applied"),Accepted&&bApply);
    if(Accepted&&bApply)Solver=Trial;
    else {Mesh->BoneSpaceTransforms=Original;Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();}
    return Out;
}
