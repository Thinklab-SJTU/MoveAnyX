#include "SensorSurfaceQuery.h"
#include "Algo/Sort.h"
#include "Components/SkinnedMeshComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "StaticMeshResources.h"
#include "Engine/SkinnedAsset.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "ProceduralMeshComponent.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"
#include "Dom/JsonObject.h"
#include "Serialization/JsonSerializer.h"

namespace
{
bool Visible(const UPrimitiveComponent* C)
{
    return IsValid(C) && C->IsRegistered() && C->IsVisible() && !C->bHiddenInGame
        && C->bRenderInMainPass && !C->ComponentHasTag(TEXT("WalkAnywhere.SensorProxy"));
}
bool BoxHit(const FBox& Box, const FVector& Start, const FVector& Direction, double Limit)
{
    double Near=0.0, Far=Limit;
    for (int Axis=0; Axis<3; ++Axis)
    {
        if (FMath::Abs(Direction[Axis]) < 1.e-12)
        { if (Start[Axis]<Box.Min[Axis] || Start[Axis]>Box.Max[Axis]) return false; }
        else
        {
            double A=(Box.Min[Axis]-Start[Axis])/Direction[Axis];
            double B=(Box.Max[Axis]-Start[Axis])/Direction[Axis];
            if (A>B) Swap(A,B);
            Near=FMath::Max(Near,A); Far=FMath::Min(Far,B);
            if (Near>Far) return false;
        }
    }
    return true;
}
}

void FSensorSurfaceQuery::Reset()
{
    Surfaces.Reset(); Triangles.Reset(); Nodes.Reset(); Errors.Reset(); PreviousTime=-1;
    RigidTransforms.Reset(); PreviousRigidTransforms.Reset(); VelocityInterval=0;
}

bool FSensorSurfaceQuery::Snapshot(UWorld* World, const FVector& Origin, double RangeCm,
    const AActor* Sensor, const UPrimitiveComponent* IgnoredMount, bool bIncludeStaticVisuals)
{
    bStaticVisuals=bIncludeStaticVisuals;
    TArray<FSurface> Previous=MoveTemp(Surfaces);
    Surfaces.Reset(); Triangles.Reset(); Nodes.Reset(); Errors.Reset();
    const double Now=World->GetTimeSeconds();
    const double Dt=PreviousTime>=0 ? Now-PreviousTime : 0;
    VelocityInterval=Dt;
    PreviousRigidTransforms=MoveTemp(RigidTransforms);
    RigidTransforms.Reset();
    PreviousTime=Now;
    auto Error=[&](UPrimitiveComponent* C, const TCHAR* Reason)
    { Errors.Add(C->GetPathName()+TEXT(": ")+Reason); };
    for (TActorIterator<AActor> It(World); It; ++It)
    {
        AActor* Actor=*It;
        if (Actor==Sensor) continue;
        TArray<UPrimitiveComponent*> Components;
        Actor->GetComponents(Components);
        for (UPrimitiveComponent* C : Components)
        {
            if (C==IgnoredMount || !IsValid(C) || !C->IsRegistered()
                || C->Bounds.GetBox().ComputeSquaredDistanceToPoint(Origin)>RangeCm*RangeCm) continue;
            // World collision also includes kinematically moved rigid props.
            // ComponentVelocity can stay zero after teleport/manual placement.
            // Keep material-point transforms to include translation and rotation;
            // exact displayed skin/procedural velocities below take precedence.
            if (C->IsQueryCollisionEnabled() && !C->ComponentHasTag(TEXT("WalkAnywhere.SensorProxy")))
                RigidTransforms.Add(C,C->GetComponentTransform());
            if (Actor->IsHidden() || !Visible(C)) continue;
            FSurface Surface; Surface.Component=C;
            const FTransform Transform=C->GetComponentTransform();
            if (USkinnedMeshComponent* Mesh=Cast<USkinnedMeshComponent>(C))
            {
                const USkinnedAsset* Asset=Mesh->GetSkinnedAsset();
                if (!Asset) continue; // Empty placeholder components render no surface.
                const FSkeletalMeshRenderData* Data=Asset ? Asset->GetResourceForRendering() : nullptr;
                if (!Data || !Data->LODRenderData.IsValidIndex(0))
                { Error(C,TEXT("Missing LOD0 render data")); continue; }
                const FSkeletalMeshLODRenderData& Lod=Data->LODRenderData[0];
                const FSkinWeightVertexBuffer* Weights=Mesh->GetSkinWeightBuffer(0);
                if (!Weights || !Weights->GetDataVertexBuffer()->GetWeightData()
                    || !Lod.StaticVertexBuffers.PositionVertexBuffer.GetVertexData()
                    || !Lod.MultiSizeIndexContainer.IsIndexBufferValid()
                    || Mesh->GetBaseComponent()->GetComponentSpaceTransforms().Num()<Asset->GetRefBasesInvMatrix().Num())
                { Error(C,TEXT("Missing CPU skin buffers or final bone transforms")); continue; }
                TArray<FMatrix44f> Matrices; Mesh->CacheRefToLocalMatrices(Matrices);
                TArray<FVector3f> Positions;
                USkinnedMeshComponent::ComputeSkinnedPositions(Mesh,Positions,Matrices,Lod,*Weights);
                for (const FVector3f& P : Positions) Surface.Positions.Add(Transform.TransformPosition(FVector(P)));
                TArray<uint32> All; Lod.MultiSizeIndexContainer.GetIndexBuffer(All);
                for (const FSkelMeshRenderSection& Section : Lod.RenderSections)
                {
                    if (Section.bDisabled || !Mesh->IsMaterialSectionShown(Section.MaterialIndex,0)) continue;
                    const uint64 End=uint64(Section.BaseIndex)+uint64(Section.NumTriangles)*3;
                    if (End>uint64(All.Num())) { Error(C,TEXT("Invalid section index range")); continue; }
                    for (uint64 I=Section.BaseIndex; I<End; ++I) Surface.Indices.Add(All[int32(I)]);
                }
            }
            else if (UProceduralMeshComponent* Procedural=Cast<UProceduralMeshComponent>(C))
            {
                for (int32 S=0; S<Procedural->GetNumSections(); ++S)
                {
                    const FProcMeshSection* Section=Procedural->GetProcMeshSection(S);
                    if (!Section || !Section->bSectionVisible) continue;
                    const int32 Offset=Surface.Positions.Num();
                    for (const FProcMeshVertex& V : Section->ProcVertexBuffer)
                        Surface.Positions.Add(Transform.TransformPosition(V.Position));
                    for (uint32 I : Section->ProcIndexBuffer) Surface.Indices.Add(Offset+I);
                }
            }
            else if (bIncludeStaticVisuals && Cast<UStaticMeshComponent>(C))
            {
                UStaticMeshComponent* Static=CastChecked<UStaticMeshComponent>(C);
                if (Cast<UInstancedStaticMeshComponent>(Static))
                { Error(C,TEXT("Instanced static visual refinement is not supported")); continue; }
                const UStaticMesh* Asset=Static->GetStaticMesh();
                if (!Asset) continue;
                const FStaticMeshRenderData* Data=Asset->GetRenderData();
                if (!Data || !Data->LODResources.IsValidIndex(0))
                { Error(C,TEXT("Missing static visual LOD0")); continue; }
                const FStaticMeshLODResources& Lod=Data->LODResources[0];
                const auto& Positions=Lod.VertexBuffers.PositionVertexBuffer;
                if (!Positions.GetVertexData() || !Lod.IndexBuffer.GetNumIndices())
                { Error(C,TEXT("Missing static visual CPU buffers")); continue; }
                for (uint32 I=0; I<Positions.GetNumVertices(); ++I)
                    Surface.Positions.Add(Transform.TransformPosition(FVector(Positions.VertexPosition(I))));
                const auto Indices=Lod.IndexBuffer.GetArrayView();
                for (const FStaticMeshSection& Section : Lod.Sections)
                {
                    const uint64 End=uint64(Section.FirstIndex)+uint64(Section.NumTriangles)*3;
                    if (End>uint64(Indices.Num())) { Error(C,TEXT("Invalid static visual section")); continue; }
                    for (uint64 I=Section.FirstIndex; I<End; ++I) Surface.Indices.Add(Indices[int32(I)]);
                }
            }
            else continue; // Default ray sensors keep their existing static collision query.
            bool Valid=Surface.Indices.Num()%3==0;
            for (uint32 I : Surface.Indices) Valid &= I<uint32(Surface.Positions.Num());
            if (!Valid) { Error(C,TEXT("Invalid surface triangle indices")); continue; }
            const FSurface* Old=Previous.FindByPredicate([&](const FSurface& P){ return P.Component==C; });
            if (Old && Old->Positions.Num()==Surface.Positions.Num() && Old->Indices==Surface.Indices && Dt>1.e-6)
            {
                Surface.Velocities.Reserve(Surface.Positions.Num());
                for (int32 V=0; V<Surface.Positions.Num(); ++V)
                    Surface.Velocities.Add((Surface.Positions[V]-Old->Positions[V])/Dt);
            }
            const int32 SurfaceIndex=Surfaces.Num();
            for (int32 I=0; I<Surface.Indices.Num(); I+=3)
            {
                FTriangle T; T.Surface=SurfaceIndex; T.Index=I;
                T.A=Surface.Positions[Surface.Indices[I]];
                T.B=Surface.Positions[Surface.Indices[I+1]];
                T.C=Surface.Positions[Surface.Indices[I+2]];
                T.Box=FBox(ForceInit); T.Box+=T.A; T.Box+=T.B; T.Box+=T.C;
                Triangles.Add(T);
            }
            Surfaces.Add(MoveTemp(Surface));
        }
    }
    if (!Triangles.IsEmpty()) BuildNode(0,Triangles.Num());
    for (const FString& E : Errors) UE_LOG(LogTemp,Error,TEXT("[SensorSurfaceQuery] %s"),*E);
    return Errors.IsEmpty();
}

int32 FSensorSurfaceQuery::BuildNode(int32 Begin, int32 Count)
{
    FNode N; N.Begin=Begin; N.Count=Count; N.Box=FBox(ForceInit);
    for (int32 I=Begin; I<Begin+Count; ++I) N.Box+=Triangles[I].Box;
    const int32 Index=Nodes.Add(N);
    if (Count>8)
    {
        const FVector Ext=N.Box.GetSize();
        const int Axis=Ext.X>=Ext.Y && Ext.X>=Ext.Z ? 0 : (Ext.Y>=Ext.Z ? 1 : 2);
        Algo::Sort(MakeArrayView(Triangles.GetData()+Begin,Count),[Axis](const FTriangle& A,const FTriangle& B)
            { return A.Box.GetCenter()[Axis]<B.Box.GetCenter()[Axis]; });
        const int32 Left=BuildNode(Begin,Count/2), Right=BuildNode(Begin+Count/2,Count-Count/2);
        Nodes[Index].Left=Left; Nodes[Index].Right=Right; Nodes[Index].Count=0;
    }
    return Index;
}

bool FSensorSurfaceQuery::Trace(UWorld* World,const FVector& Start,const FVector& End,
    FCollisionQueryParams Params,FHitResult& Hit,FVector* Velocity,double SurfaceEdgeToleranceCm) const
{
    // Do not let approximate physics bodies occlude the exact sampled meshes.
    for (const FSurface& S : Surfaces) if (S.Component.IsValid()) Params.AddIgnoredComponent(S.Component.Get());
    bool Found=!bStaticVisuals && World->LineTraceSingleByChannel(Hit,Start,End,ECC_Visibility,Params);
    if (Velocity)
    {
        *Velocity=FVector::ZeroVector;
        if (Found && Hit.GetComponent())
        {
            UPrimitiveComponent* C=Hit.GetComponent();
            const FTransform* Current=RigidTransforms.Find(C);
            const FTransform* Previous=PreviousRigidTransforms.Find(C);
            if (C->IsSimulatingPhysics(Hit.BoneName))
                *Velocity=C->GetPhysicsLinearVelocityAtPoint(Hit.ImpactPoint,Hit.BoneName);
            else if (Current && Previous && VelocityInterval>1.e-6)
                *Velocity=(Hit.ImpactPoint-Previous->TransformPosition(Current->InverseTransformPosition(Hit.ImpactPoint)))/VelocityInterval;
            else *Velocity=C->GetComponentVelocity();
        }
    }
    const double Length=(End-Start).Length();
    if (Length<1.e-8) return Found;
    const FVector Direction=(End-Start)/Length;
    double Limit=Found ? Hit.Distance : Length;
    TArray<int32,TInlineAllocator<64>> Stack;
    if (!Nodes.IsEmpty()) Stack.Add(0);
    while (!Stack.IsEmpty())
    {
        const FNode& N=Nodes[Stack.Pop(EAllowShrinking::No)];
        if (!BoxHit(N.Box.ExpandBy(SurfaceEdgeToleranceCm),Start,Direction,Limit)) continue;
        if (N.Left!=INDEX_NONE) { Stack.Add(N.Left); Stack.Add(N.Right); continue; }
        for (int32 I=N.Begin; I<N.Begin+N.Count; ++I)
        {
            const FTriangle& T=Triangles[I];
            const FVector E1=T.B-T.A,E2=T.C-T.A,P=FVector::CrossProduct(Direction,E2);
            const double Det=FVector::DotProduct(E1,P);
            if (FMath::Abs(Det)<1.e-10) continue; // Two-sided scan surface.
            const FVector From=Start-T.A;
            const double U=FVector::DotProduct(From,P)/Det;
            // Explicit world-space edge budget for float32 vertex/RPC rounding.
            // Convert to barycentric distances using each triangle's altitude.
            // Default ray sensors pass zero and retain exact old behavior.
            const double Area=FVector::CrossProduct(E1,E2).Length();
            const double UPad=SurfaceEdgeToleranceCm*E2.Length()/Area;
            const double VPad=SurfaceEdgeToleranceCm*E1.Length()/Area;
            const double SumPad=SurfaceEdgeToleranceCm*(E2-E1).Length()/Area;
            if (U < -UPad || U > 1+SumPad+VPad) continue;
            const FVector Q=FVector::CrossProduct(From,E1);
            const double V=FVector::DotProduct(Direction,Q)/Det;
            if (V < -VPad || U+V > 1+SumPad) continue;
            const double Distance=FVector::DotProduct(E2,Q)/Det;
            if (Distance<0 || Distance>Limit) continue;
            const FSurface& S=Surfaces[T.Surface];
            UPrimitiveComponent* C=S.Component.Get(); if (!C) continue;
            FVector Normal=FVector::CrossProduct(E1,E2).GetSafeNormal();
            if (FVector::DotProduct(Normal,Direction)>0) Normal=-Normal;
            Hit=FHitResult(C->GetOwner(),C,Start+Direction*Distance,Normal);
            Hit.bBlockingHit=true; Hit.Distance=Distance; Hit.Time=Distance/Length;
            Hit.TraceStart=Start; Hit.TraceEnd=End; Hit.FaceIndex=T.Index/3;
            Limit=Distance; Found=true;
            if (Velocity)
            {
                *Velocity=S.Velocities.IsEmpty() ? C->GetComponentVelocity() :
                    S.Velocities[S.Indices[T.Index]]*(1-U-V)+S.Velocities[S.Indices[T.Index+1]]*U
                    +S.Velocities[S.Indices[T.Index+2]]*V;
            }
        }
    }
    return Found;
}

FString FSensorSurfaceQuery::Diagnostics() const
{
    auto J=MakeShared<FJsonObject>();
    J->SetNumberField(TEXT("surface_components"),Surfaces.Num());
    J->SetNumberField(TEXT("triangles"),Triangles.Num());
    J->SetStringField(TEXT("geometry"),bStaticVisuals
        ? TEXT("visible_lod0_skin_procedural_and_static_triangles")
        : TEXT("visible_lod0_skin_and_procedural_triangles_plus_world_collision"));
    J->SetBoolField(TEXT("include_static_visual_triangles"),bStaticVisuals);
    TArray<TSharedPtr<FJsonValue>> Values;
    for (const FString& E : Errors) Values.Add(MakeShared<FJsonValueString>(E));
    J->SetArrayField(TEXT("errors"),Values);
    FString Result; FJsonSerializer::Serialize(J,TJsonWriterFactory<>::Create(&Result)); return Result;
}
