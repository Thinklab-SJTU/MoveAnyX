#include "G1ReplayActor.h"
#include "HumanoidRig.h"
#include "Components/PoseableMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkinWeightVertexBuffer.h"
#if WITH_EDITOR
#include "Rendering/SkeletalMeshModel.h"
#endif
#include "ProceduralMeshComponent.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

namespace
{
FString PoseJson(const TSharedRef<FJsonObject>& Value)
{
    FString Out;FJsonSerializer::Serialize(Value,TJsonWriterFactory<>::Create(&Out));return Out;
}
FString PoseError(const FString& Error)
{
    auto Value=MakeShared<FJsonObject>();Value->SetStringField(TEXT("error"),Error);return PoseJson(Value);
}
TArray<TSharedPtr<FJsonValue>> Numbers(const FVector& Point)
{
    return {MakeShared<FJsonValueNumber>(Point.X),MakeShared<FJsonValueNumber>(Point.Y),MakeShared<FJsonValueNumber>(Point.Z)};
}
TArray<TSharedPtr<FJsonValue>> RotationNumbers(const FQuat& Q)
{
    return {MakeShared<FJsonValueNumber>(Q.X),MakeShared<FJsonValueNumber>(Q.Y),MakeShared<FJsonValueNumber>(Q.Z),MakeShared<FJsonValueNumber>(Q.W)};
}
bool ReadNumbers(const TSharedPtr<FJsonObject>& Value,const TCHAR* Key,int32 Count,TArray<double>& Out)
{
    const TArray<TSharedPtr<FJsonValue>>* Items=nullptr;
    if(!Value->TryGetArrayField(Key,Items)||Items->Num()!=Count)return false;
    Out.Reset();
    for(const auto& Item:*Items)
    {
        double Number=0;if(!Item->TryGetNumber(Number)||!FMath::IsFinite(Number))return false;
        Out.Add(Number);
    }
    return true;
}

// Older packets named the two replay slots after the original paired bodies.
bool ResolvePoseTrack(const TSharedPtr<FJsonObject>& Request, FString& Track)
{
    if (Request->HasField(TEXT("track")))
        return Request->TryGetStringField(TEXT("track"), Track)
            && (Track == TEXT("source") || Track == TEXT("target"))
            && !Request->HasField(TEXT("rig"));
    FString Legacy;
    if (!Request->TryGetStringField(TEXT("rig"), Legacy)) return false;
    if (Legacy == TEXT("smplx")) Track = TEXT("source");
    else if (Legacy == TEXT("g1")) Track = TEXT("target");
    else return false;
    return true;
}

}

bool AG1ReplayActor::LevelGroundedTaskBox(const FString& Embodiment)
{
    const int32 Side = ResolveReplayBodyOrTrack(Embodiment);
    if (Side == INDEX_NONE) return Fail(TEXT("Unknown replay body or track for grounded box leveling"));
    const int32 Index = ObjectRoles.IndexOfByKey(Side == 0 ? TEXT("source_object") : TEXT("target_object"));
    if (!ObjectParts.IsValidIndex(Index) || !IsValid(ObjectParts[Index]) || !ObjectLocalCenters.IsValidIndex(Index))
        return Fail(TEXT("Grounded box leveling requires a loaded task object"));

    UProceduralMeshComponent* Part = ObjectParts[Index];
    FTransform Pose = Part->GetComponentTransform();
    const FVector Forward = Pose.GetRotation().GetForwardVector();
    if (Forward.SizeSquared2D() <= UE_SMALL_NUMBER)
        return Fail(TEXT("Grounded box pose has no horizontal heading"));
    const FVector LocalCentre = ObjectLocalCenters[Index];
    const FVector Centre = Pose.TransformPosition(LocalCentre);
    Pose.SetRotation(FQuat(FVector::UpVector, FMath::Atan2(Forward.Y, Forward.X)));
    Pose.AddToTranslation(Centre - Pose.TransformPosition(LocalCentre));
    Part->SetWorldTransform(Pose, false, nullptr, ETeleportType::TeleportPhysics);
    Error.Empty();
    return true;
}

FString AG1ReplayActor::ReadReplaySoleContacts(const FString& Track)
{
    if (Track == TEXT("source")) return PoseJson(SourceFootGrounding.Soles.Read(SourceSkeletalMesh));
    if (Track == TEXT("target")) return PoseJson(TargetFootGrounding.Soles.Read(TargetSkeletalMesh));
    return PoseError(TEXT("Foot contact inspection requires a source or target track"));
}

namespace
{
bool ReplayLegBranches(USkeletalMesh& Asset, TArray<int32> (&Legs)[2])
{
    const auto& Ref = Asset.GetRefSkeleton();
    for (int32 Side = 0; Side < 2; ++Side)
    {
        const auto Leg = HumanoidRig::ResolveLeg(Asset, Side == 0);
        if (!Leg.IsValid()) return false;
        for (int32 Bone = Ref.FindBoneIndex(Leg.Ankle); Bone != INDEX_NONE; Bone = Ref.GetParentIndex(Bone))
            Legs[Side].Insert(Bone, 0);
    }
    int32 Common = 0;
    while (Legs[0].IsValidIndex(Common) && Legs[1].IsValidIndex(Common)
        && Legs[0][Common] == Legs[1][Common]) ++Common;
    for (auto& Leg : Legs) Leg.RemoveAt(0, Common);
    return Common > 0 && !Legs[0].IsEmpty() && !Legs[1].IsEmpty();
}
}

FString AG1ReplayActor::ReadReplayLegPose(const FString& Track, bool bIncludeBindPose)
{
    if (Track != TEXT("source") && Track != TEXT("target")) return PoseError(TEXT("Unknown replay track"));
    const bool bSource = Track == TEXT("source");
    auto* Mesh = bSource ? SourceSkeletalMesh : TargetSkeletalMesh;
    auto& Geometry = bSource ? SourceFootGrounding.Soles : TargetFootGrounding.Soles;
    FString GeometryError;
    if (!Geometry.Prepare(Mesh, GeometryError)) return PoseError(GeometryError);
    auto* Asset = CastChecked<USkeletalMesh>(Mesh->GetSkinnedAsset());
    TArray<int32> Legs[2];
    if (!ReplayLegBranches(*Asset, Legs)) return PoseError(TEXT("Cannot resolve independent leg branches"));
    const auto& Ref = Asset->GetRefSkeleton();
    TArray<TSharedPtr<FJsonValue>> Feet;
    for (int32 Side = 0; Side < 2; ++Side)
    {
        auto Foot = MakeShared<FJsonObject>();
        const auto Contact = Geometry.Measure(Mesh, Side);
        Foot->SetBoolField(TEXT("floor_hit"), Contact.bValid);
        Foot->SetArrayField(TEXT("sole_world_cm"), Numbers(Contact.Sole));
        if (Contact.bValid)
        {
            Foot->SetArrayField(TEXT("floor_world_cm"), Numbers(Contact.Floor));
            Foot->SetArrayField(TEXT("normal"), Numbers(Contact.Normal));
        }
        if (bIncludeBindPose)
        {
            auto& LOD = Asset->GetResourceForRendering()->LODRenderData[0];
            TArray<FMatrix44f> Matrices;
            Mesh->CacheRefToLocalMatrices(Matrices);
            const FTransform Ankle = Mesh->GetSocketTransform(Geometry.Feet[Side].Ankle, RTS_World);
            TArray<TSharedPtr<FJsonValue>> Points;
            TArray<TSharedPtr<FJsonValue>> VertexIndices;
            for (int32 V : Geometry.Feet[Side].Vertices)
            {
                const FVector World = Mesh->GetComponentTransform().TransformPosition(FVector(
                    USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh, V, LOD, LOD.SkinWeightVertexBuffer, Matrices)));
                Points.Add(MakeShared<FJsonValueArray>(Numbers(
                    Ankle.GetRotation().UnrotateVector(World - Ankle.GetLocation()))));
                VertexIndices.Add(MakeShared<FJsonValueNumber>(V));
            }
            Foot->SetArrayField(TEXT("foot_surface_cm"), Points);
            Foot->SetArrayField(TEXT("foot_surface_vertex_indices"), VertexIndices);
        }
        TArray<TSharedPtr<FJsonValue>> Chain;
        for (int32 Bone : Legs[Side])
        {
            auto Entry = MakeShared<FJsonObject>();
            FName Name = Ref.GetBoneName(Bone);
            const FTransform World = Mesh->GetSocketTransform(Name, RTS_World);
            Entry->SetStringField(TEXT("name"), Name.ToString());
            Entry->SetArrayField(TEXT("world_cm"), Numbers(World.GetLocation()));
            Entry->SetArrayField(TEXT("world_xyzw"), RotationNumbers(World.GetRotation()));
            Entry->SetArrayField(TEXT("local_xyzw"), RotationNumbers(Mesh->BoneSpaceTransforms[Bone].GetRotation()));
            if (bIncludeBindPose)
            {
                const auto& Reference = Ref.GetRefBonePose();
                FQuat Rotation = Reference[Bone].GetRotation();
                for (int32 P = Ref.GetParentIndex(Bone); P != INDEX_NONE; P = Ref.GetParentIndex(P))
                    Rotation = Reference[P].GetRotation() * Rotation;
                Entry->SetArrayField(TEXT("bind_xyzw"), RotationNumbers(Rotation.GetNormalized()));
                Entry->SetArrayField(TEXT("local_bind_xyzw"), RotationNumbers(Reference[Bone].GetRotation()));
            }
            Chain.Add(MakeShared<FJsonValueObject>(Entry));
        }
        Foot->SetArrayField(TEXT("chain"), Chain);
        Feet.Add(MakeShared<FJsonValueObject>(Foot));
    }
    auto Result = MakeShared<FJsonObject>();
    Result->SetArrayField(TEXT("feet"), Feet);
    return PoseJson(Result);
}

FString AG1ReplayActor::ReadReplaySoleVertex(const FString& Track, int32 Side, int32 Vertex)
{
    if ((Track != TEXT("source") && Track != TEXT("target")) || Side < 0 || Side >= 2)
        return PoseError(TEXT("Invalid replay foot"));
    const bool bSource = Track == TEXT("source");
    auto* Mesh = bSource ? SourceSkeletalMesh : TargetSkeletalMesh;
    auto& Geometry = bSource ? SourceFootGrounding.Soles : TargetFootGrounding.Soles;
    FString GeometryError;
    if (!Geometry.Prepare(Mesh, GeometryError)) return PoseError(GeometryError);
    if (!Geometry.Feet[Side].Vertices.Contains(Vertex)) return PoseError(TEXT("Vertex is outside the replay sole"));
    auto* Asset = CastChecked<USkeletalMesh>(Mesh->GetSkinnedAsset());
    auto& LOD = Asset->GetResourceForRendering()->LODRenderData[0];
    TArray<FMatrix44f> Matrices;
    Mesh->CacheRefToLocalMatrices(Matrices);
    const FVector Point = Mesh->GetComponentTransform().TransformPosition(FVector(
        USkinnedMeshComponent::GetSkinnedVertexPosition(Mesh, Vertex, LOD, LOD.SkinWeightVertexBuffer, Matrices)));
    auto Result = MakeShared<FJsonObject>();
    Result->SetArrayField(TEXT("world_cm"), Numbers(Point));
    return PoseJson(Result);
}

FString AG1ReplayActor::ApplyReplayLegPose(const FString& PacketJson)
{
    TSharedPtr<FJsonObject> Packet;
    if (!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(PacketJson), Packet) || !Packet.IsValid())
        return PoseError(TEXT("Invalid grounded pose packet"));
    FString Track;
    if (!ResolvePoseTrack(Packet, Track)) return PoseError(TEXT("Invalid grounded pose track"));
    auto* Mesh = Track == TEXT("source") ? SourceSkeletalMesh : TargetSkeletalMesh;
    auto* Asset = Mesh ? Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()) : nullptr;
    TArray<int32> Legs[2];
    if (!Asset || !ReplayLegBranches(*Asset, Legs)) return PoseError(TEXT("Cannot bind grounded pose to legs"));
    const TArray<TSharedPtr<FJsonValue>>* Bones = nullptr;
    if (!Packet->TryGetArrayField(TEXT("bones"), Bones) || Bones->Num() > Legs[0].Num() + Legs[1].Num())
        return PoseError(TEXT("Invalid grounded joint count"));
    TMap<int32,FQuat> Rotations;
    for (const auto& Value : *Bones)
    {
        const auto Joint = Value->AsObject();
        FString Name;
        TArray<double> Q;
        if (!Joint.IsValid() || !Joint->TryGetStringField(TEXT("name"), Name)
            || !ReadNumbers(Joint, TEXT("local_xyzw"), 4, Q))
            return PoseError(TEXT("Invalid grounded joint"));
        const int32 Index = Mesh->GetBoneIndex(FName(*Name));
        const FQuat Rotation(Q[0], Q[1], Q[2], Q[3]);
        if ((!Legs[0].Contains(Index) && !Legs[1].Contains(Index)) || Rotations.Contains(Index)
            || !Mesh->BoneSpaceTransforms.IsValidIndex(Index) || !Rotation.IsNormalized())
            return PoseError(TEXT("Joint outside selected legs or invalid rotation: ") + Name);
        Rotations.Add(Index, Rotation);
    }
    for (const auto& It : Rotations) Mesh->BoneSpaceTransforms[It.Key].SetRotation(It.Value);
    Mesh->MarkRefreshTransformDirty();
    Mesh->RefreshBoneTransforms();
    auto Result = MakeShared<FJsonObject>();
    Result->SetNumberField(TEXT("joints_written"), Rotations.Num());
    return PoseJson(Result);
}

FString AG1ReplayActor::ReadObjectRelativePose(const FString& RequestJson)
{
    // Read-only pose inspection is also needed to audit native HoiNav. Do not
    // require a contact solver merely to observe the evaluated skeleton.
    TSharedPtr<FJsonObject> Request;
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(RequestJson),Request)||!Request.IsValid())
        return PoseError(TEXT("Invalid native pose request"));
    FString Track;if (!ResolvePoseTrack(Request, Track))
        return PoseError(TEXT("Native pose request needs a source or target track"));
    UPoseableMeshComponent* Mesh=Track==TEXT("source")?SourceSkeletalMesh:TargetSkeletalMesh;
    USkeletalMesh* Asset=Mesh?Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()):nullptr;
    if(!Asset)return PoseError(TEXT("Native skeletal mesh is unavailable"));
    const TArray<TSharedPtr<FJsonValue>>* Names=nullptr;
    if(!Request->TryGetArrayField(TEXT("bones"),Names)||Names->Num()>Asset->GetRefSkeleton().GetNum())
        return PoseError(TEXT("Native bone names are missing or exceed the limit"));
    auto Result=MakeShared<FJsonObject>();TArray<TSharedPtr<FJsonValue>> Bones;
    for(const auto& Item:*Names)
    {
        FString Name;if(!Item->TryGetString(Name)||Mesh->GetBoneIndex(FName(*Name))==INDEX_NONE)
            return PoseError(TEXT("Native bone does not exist: ")+Name);
        const FTransform Pose=Mesh->GetSocketTransform(FName(*Name),RTS_Actor);
        auto Bone=MakeShared<FJsonObject>();Bone->SetStringField(TEXT("name"),Name);
        Bone->SetArrayField(TEXT("position_cm"),Numbers(Pose.GetLocation()));
        Bone->SetArrayField(TEXT("rotation_xyzw"),RotationNumbers(Pose.GetRotation()));
        Bones.Add(MakeShared<FJsonValueObject>(Bone));
    }
    Result->SetArrayField(TEXT("bones"),Bones);
    const TArray<TSharedPtr<FJsonValue>>* Roles = nullptr;
    if (Request->HasField(TEXT("roles")))
    {
        if (!Request->TryGetArrayField(TEXT("roles"), Roles) || Roles->Num() > 256)
            return PoseError(TEXT("Invalid semantic role list"));
        auto Bindings = MakeShared<FJsonObject>();
        for (const auto& Item : *Roles)
        {
            FString Landmark;
            if (!Item->TryGetString(Landmark) || Landmark.IsEmpty())
                return PoseError(TEXT("Empty semantic role"));
            const FName Bone = HumanoidRig::ResolveBone(*Asset, FName(*Landmark));
            if (Bone.IsNone()) return PoseError(TEXT("Unbound semantic role: ") + Landmark);
            Bindings->SetStringField(Landmark, Bone.ToString());
        }
        Result->SetObjectField(TEXT("role_bones"), Bindings);
        const FReferenceSkeleton& Ref = Asset->GetRefSkeleton();
        TArray<TSharedPtr<FJsonValue>> Parents;
        for (int32 Index = 0; Index < Ref.GetNum(); ++Index)
            Parents.Add(MakeShared<FJsonValueNumber>(Ref.GetParentIndex(Index)));
        Result->SetArrayField(TEXT("parent_indices"), Parents);
    }
    TArray<TSharedPtr<FJsonValue>> AvailableBones;
    for(const auto& Bone:Asset->GetRefSkeleton().GetRefBoneInfo())
        AvailableBones.Add(MakeShared<FJsonValueString>(Bone.Name.ToString()));
    Result->SetArrayField(TEXT("available_bones"),AvailableBones);
    const int32 ObjectIndex=ObjectRoles.IndexOfByKey(Track==TEXT("source")?TEXT("source_object"):TEXT("target_object"));
    if(!ObjectParts.IsValidIndex(ObjectIndex))return PoseError(TEXT("Native task object is unavailable"));
    const FTransform ObjectPose=ObjectParts[ObjectIndex]->GetComponentTransform().GetRelativeTransform(GetActorTransform());
    Result->SetArrayField(TEXT("object_position_cm"),Numbers(ObjectPose.GetLocation()));
    Result->SetArrayField(TEXT("object_rotation_xyzw"),RotationNumbers(ObjectPose.GetRotation()));
    const TSharedPtr<FJsonObject>* Materials=nullptr;
    if(Request->TryGetObjectField(TEXT("material_vertices"),Materials))
    {
        if(!RefreshHandSurfaceVertices(Mesh,true))return PoseError(TEXT("Cannot read actual skinned hand vertices"));
        const FHandSurfaceVertexCache& Cache=Track==TEXT("source")?SourceHandSurfaceCache:TargetHandSurfaceCache;
        auto Points=MakeShared<FJsonObject>();
        for(const FString Side:{TEXT("left"),TEXT("right")})
        {
            double Raw=0;if(!(*Materials)->TryGetNumberField(Side,Raw))continue;
            const int32 Vertex=static_cast<int32>(Raw);
            const auto& Indices=Side==TEXT("left")?Cache.LeftVertexIndices:Cache.RightVertexIndices;
            FVector Position;
            if(Raw!=Vertex||!Indices.Contains(Vertex)||!GetHandSurfaceVertexActorPosition(Mesh,Vertex,Position))
                return PoseError(TEXT("Material vertex is not on the requested hand: ")+Side);
            auto Point=MakeShared<FJsonObject>();Point->SetNumberField(TEXT("vertex_index"),Vertex);
            Point->SetArrayField(TEXT("position_cm"),Numbers(Position));Points->SetObjectField(Side,Point);
        }
        Result->SetObjectField(TEXT("materials"),Points);
    }
    Result->SetBoolField(TEXT("pose_applied"),bObjectRelativePoseApplied);
    Result->SetArrayField(TEXT("mesh_relative_location_cm"),Numbers(Mesh->GetRelativeLocation()));
    return PoseJson(Result);
}

FString AG1ReplayActor::ExportObjectRelativeHandGeometry(const FString& RequestJson)
{
    // This exports the displayed mesh without changing its pose or policy.
    TSharedPtr<FJsonObject> Request;
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(RequestJson),Request)||!Request.IsValid())
        return PoseError(TEXT("Invalid native hand export request"));
    FString Track,Directory;
    if(!ResolvePoseTrack(Request, Track)
        ||!Request->TryGetStringField(TEXT("directory"),Directory)||Directory.IsEmpty())
        return PoseError(TEXT("Native hand export needs a rig and fresh directory"));
    Directory=FPaths::ConvertRelativePathToFull(Directory);
    UPoseableMeshComponent* Mesh=Track==TEXT("source")?SourceSkeletalMesh:TargetSkeletalMesh;
    if(!RefreshHandSurfaceVertices(Mesh,true))return PoseError(TEXT("Cannot skin native hand geometry"));
    const FHandSurfaceVertexCache& Cache=Track==TEXT("source")?SourceHandSurfaceCache:TargetHandSurfaceCache;
    if(!IFileManager::Get().MakeDirectory(*Directory,true))return PoseError(TEXT("Cannot create native geometry directory"));
    bool bIncludeTopology=false;Request->TryGetBoolField(TEXT("include_topology"),bIncludeTopology);
    bool bIncludeSkinBinding=false;Request->TryGetBoolField(TEXT("include_skin_binding"),bIncludeSkinBinding);
    const USkeletalMesh* SkinAsset=Cast<USkeletalMesh>(Mesh->GetSkinnedAsset());
    const TArray<int32>* ImportVertices = nullptr;
#if WITH_EDITOR
    bool bIncludeImportVertices = false;
    Request->TryGetBoolField(TEXT("include_import_vertices"), bIncludeImportVertices);
    if (bIncludeImportVertices && SkinAsset)
    {
        const FSkeletalMeshModel* Imported = SkinAsset->GetImportedModel();
        const FSkeletalMeshRenderData* Render = Mesh->GetSkeletalMeshRenderData();
        if (Imported && !Imported->LODModels.IsEmpty() && Render && !Render->LODRenderData.IsEmpty())
        {
            const auto& Map = Imported->LODModels[0].MeshToImportVertexMap;
            if (Map.Num() == static_cast<int32>(Render->LODRenderData[0].GetNumVertices()))
                ImportVertices = &Map;
        }
    }
#endif
    const FSkeletalMeshRenderData* SkinData=Mesh->GetSkeletalMeshRenderData();
    FSkinWeightVertexBuffer* SkinWeights=bIncludeSkinBinding?Mesh->GetSkinWeightBuffer(0):nullptr;
    if(bIncludeSkinBinding&&(!SkinAsset||!SkinData||SkinData->LODRenderData.IsEmpty()||!SkinWeights
        ||Mesh->LeaderPoseComponent.IsValid()))return PoseError(TEXT("Native independent skin binding is unavailable"));
    TArray<uint32> MeshTriangles;
    if(bIncludeTopology)
    {
        const FSkeletalMeshRenderData* RenderData=Mesh->GetSkeletalMeshRenderData();
        if(!RenderData||RenderData->LODRenderData.IsEmpty())return PoseError(TEXT("Native hand topology is unavailable"));
        RenderData->LODRenderData[0].MultiSizeIndexContainer.GetIndexBuffer(MeshTriangles);
        if(MeshTriangles.IsEmpty()||MeshTriangles.Num()%3)return PoseError(TEXT("Native hand triangle buffer is invalid"));
    }
    auto Result=MakeShared<FJsonObject>();
    for(const FString Side:{TEXT("left"),TEXT("right")})
    {
        const auto& Primary=Side==TEXT("left")?Cache.LeftVertexIndices:Cache.RightVertexIndices;
        const auto& PrimarySet=Side==TEXT("left")?Cache.LeftVertexSet:Cache.RightVertexSet;
        TArray<int32> Indices=Primary;
        TArray<int32> Triangles;
        if(bIncludeTopology)
        {
            TMap<int32,int32> LocalIndices;
            for(int32 I=0;I<Indices.Num();++I)LocalIndices.Add(Indices[I],I);
            // Include neighboring forearm vertices so triangles crossing the
            // hand boundary are tested rather than silently discarded.
            for(int32 I=0;I<MeshTriangles.Num();I+=3)
            {
                if(!PrimarySet.Contains(MeshTriangles[I])&&!PrimarySet.Contains(MeshTriangles[I+1])
                    &&!PrimarySet.Contains(MeshTriangles[I+2]))continue;
                for(int32 K=0;K<3;++K)
                {
                    const int32 Vertex=static_cast<int32>(MeshTriangles[I+K]);
                    const int32* Existing=LocalIndices.Find(Vertex);
                    if(Existing)Triangles.Add(*Existing);
                    else
                    {
                        const int32 Local=Indices.Add(Vertex);LocalIndices.Add(Vertex,Local);Triangles.Add(Local);
                    }
                }
            }
        }
        const FString PositionsPath=FPaths::Combine(Directory,Side+TEXT("_positions.f32"));
        const FString IndicesPath=FPaths::Combine(Directory,Side+TEXT("_vertices.i32"));
        const FString TrianglesPath=FPaths::Combine(Directory,Side+TEXT("_triangles.i32"));
        if(IFileManager::Get().FileExists(*PositionsPath)||IFileManager::Get().FileExists(*IndicesPath))
            return PoseError(TEXT("Preserving existing native hand geometry; choose a fresh directory"));
        if(bIncludeTopology&&IFileManager::Get().FileExists(*TrianglesPath))
            return PoseError(TEXT("Preserving existing native hand triangles; choose a fresh directory"));
        TArray<float> Positions;Positions.Reserve(Indices.Num()*3);
        for(int32 Vertex:Indices)
        {
            FVector Position;if(!GetHandSurfaceVertexActorPosition(Mesh,Vertex,Position))
                return PoseError(TEXT("Missing actual hand surface vertex"));
            Positions.Add(static_cast<float>(Position.X));Positions.Add(static_cast<float>(Position.Y));Positions.Add(static_cast<float>(Position.Z));
        }
        TArray<uint8> PositionBytes,IndexBytes;
        PositionBytes.Append(reinterpret_cast<const uint8*>(Positions.GetData()),Positions.Num()*sizeof(float));
        IndexBytes.Append(reinterpret_cast<const uint8*>(Indices.GetData()),Indices.Num()*sizeof(int32));
        if(!FFileHelper::SaveArrayToFile(PositionBytes,*PositionsPath)||!FFileHelper::SaveArrayToFile(IndexBytes,*IndicesPath))
            return PoseError(TEXT("Failed to save native hand geometry"));
        auto Hand=MakeShared<FJsonObject>();Hand->SetStringField(TEXT("positions_file"),PositionsPath);
        Hand->SetStringField(TEXT("indices_file"),IndicesPath);Hand->SetNumberField(TEXT("vertices"),Indices.Num());
        if(bIncludeTopology)
        {
            TArray<uint8> TriangleBytes;
            TriangleBytes.Append(reinterpret_cast<const uint8*>(Triangles.GetData()),Triangles.Num()*sizeof(int32));
            if(!FFileHelper::SaveArrayToFile(TriangleBytes,*TrianglesPath))return PoseError(TEXT("Failed to save native hand triangles"));
            Hand->SetStringField(TEXT("triangles_file"),TrianglesPath);
            Hand->SetNumberField(TEXT("primary_vertices"),Primary.Num());
            Hand->SetNumberField(TEXT("triangles"),Triangles.Num()/3);
            Hand->SetStringField(TEXT("topology_scope"),TEXT("All actual LOD0 triangles touching a primary hand vertex, including forearm boundary"));
        }
        if (ImportVertices)
        {
            const FString MapPath = FPaths::Combine(Directory, Side + TEXT("_import_vertices.i32"));
            if (IFileManager::Get().FileExists(*MapPath))
                return PoseError(TEXT("Preserving existing import vertex map"));
            TArray<int32> Imported;
            Imported.Reserve(Indices.Num());
            for (int32 Vertex : Indices) Imported.Add((*ImportVertices)[Vertex]);
            const TArrayView<const uint8> Bytes(reinterpret_cast<const uint8*>(Imported.GetData()),
                Imported.Num() * sizeof(int32));
            if (!FFileHelper::SaveArrayToFile(Bytes, *MapPath)) return PoseError(TEXT("Cannot save import vertex map"));
            Hand->SetStringField(TEXT("import_vertices_file"), MapPath);
        }
        if(bIncludeSkinBinding)
        {
            const FSkeletalMeshLODRenderData& LOD=SkinData->LODRenderData[0];
            const int32 MaxInfluences=SkinWeights->GetMaxBoneInfluences();
            const auto& InverseBind=SkinAsset->GetRefBasesInvMatrix();
            if(MaxInfluences<=0||MaxInfluences>32)return PoseError(TEXT("Invalid native skin influence count"));
            TArray<int32> InfluenceBones;TArray<float> InfluenceWeights,InfluencePositions;
            InfluenceBones.Reserve(Indices.Num()*MaxInfluences);InfluenceWeights.Reserve(Indices.Num()*MaxInfluences);
            InfluencePositions.Reserve(Indices.Num()*MaxInfluences*3);
            for(int32 Vertex:Indices)
            {
                int32 SectionIndex=INDEX_NONE,LocalVertex=INDEX_NONE;
                LOD.GetSectionFromVertexIndex(Vertex,SectionIndex,LocalVertex);
                if(!LOD.RenderSections.IsValidIndex(SectionIndex))return PoseError(TEXT("Missing native skin section"));
                const FSkelMeshRenderSection& Section=LOD.RenderSections[SectionIndex];
                const int32 BufferVertex=Section.GetVertexBufferIndex()+LocalVertex;
                const FVector3f Rest=LOD.StaticVertexBuffers.PositionVertexBuffer.VertexPosition(BufferVertex);
                for(int32 Influence=0;Influence<MaxInfluences;++Influence)
                {
                    const uint16 RawWeight=SkinWeights->GetBoneWeight(BufferVertex,Influence);
                    const int32 MapIndex=SkinWeights->GetBoneIndex(BufferVertex,Influence);
                    if(RawWeight>0&&(!Section.BoneMap.IsValidIndex(MapIndex)
                        ||!InverseBind.IsValidIndex(Section.BoneMap[MapIndex])))return PoseError(TEXT("Invalid native skin bone map"));
                    const int32 Bone=RawWeight>0?Section.BoneMap[MapIndex]:0;
                    const FVector3f Local=RawWeight>0?FVector3f(InverseBind[Bone].TransformPosition(Rest)):FVector3f::ZeroVector;
                    InfluenceBones.Add(Bone);InfluenceWeights.Add(static_cast<float>(RawWeight)/65535.0f);
                    InfluencePositions.Add(Local.X);InfluencePositions.Add(Local.Y);InfluencePositions.Add(Local.Z);
                }
            }
            const FString BonesPath=FPaths::Combine(Directory,Side+TEXT("_influence_bones.i32"));
            const FString WeightsPath=FPaths::Combine(Directory,Side+TEXT("_influence_weights.f32"));
            const FString LocalPath=FPaths::Combine(Directory,Side+TEXT("_influence_local_cm.f32"));
            for(const FString& Path:{BonesPath,WeightsPath,LocalPath})
                if(IFileManager::Get().FileExists(*Path))return PoseError(TEXT("Preserving existing native skin binding"));
            TArray<uint8> Bytes;
            Bytes.Append(reinterpret_cast<const uint8*>(InfluenceBones.GetData()),InfluenceBones.Num()*sizeof(int32));
            if(!FFileHelper::SaveArrayToFile(Bytes,*BonesPath))return PoseError(TEXT("Cannot save native skin bone indices"));
            Bytes.Reset();Bytes.Append(reinterpret_cast<const uint8*>(InfluenceWeights.GetData()),InfluenceWeights.Num()*sizeof(float));
            if(!FFileHelper::SaveArrayToFile(Bytes,*WeightsPath))return PoseError(TEXT("Cannot save native skin weights"));
            Bytes.Reset();Bytes.Append(reinterpret_cast<const uint8*>(InfluencePositions.GetData()),InfluencePositions.Num()*sizeof(float));
            if(!FFileHelper::SaveArrayToFile(Bytes,*LocalPath))return PoseError(TEXT("Cannot save native skin bind positions"));
            Hand->SetStringField(TEXT("influence_bones_file"),BonesPath);Hand->SetStringField(TEXT("influence_weights_file"),WeightsPath);
            Hand->SetStringField(TEXT("influence_local_positions_file"),LocalPath);Hand->SetNumberField(TEXT("influences_per_vertex"),MaxInfluences);
        }
        Result->SetObjectField(Side,Hand);
    }
    if(bIncludeSkinBinding)
    {
        TArray<TSharedPtr<FJsonValue>> Bones;
        const FReferenceSkeleton& Ref=SkinAsset->GetRefSkeleton();
        for(int32 Index=0;Index<Ref.GetNum();++Index)
        {
            const FTransform Pose=Mesh->GetSocketTransform(Ref.GetBoneName(Index),RTS_Actor);
            auto Bone=MakeShared<FJsonObject>();Bone->SetNumberField(TEXT("index"),Index);
            Bone->SetStringField(TEXT("name"),Ref.GetBoneName(Index).ToString());Bone->SetNumberField(TEXT("parent"),Ref.GetParentIndex(Index));
            Bone->SetArrayField(TEXT("position_cm"),Numbers(Pose.GetLocation()));
            Bone->SetArrayField(TEXT("rotation_xyzw"),RotationNumbers(Pose.GetRotation()));
            Bone->SetArrayField(TEXT("scale"),Numbers(Pose.GetScale3D()));Bones.Add(MakeShared<FJsonValueObject>(Bone));
        }
        Result->SetArrayField(TEXT("skin_bones"),Bones);
        Result->SetStringField(TEXT("skin_binding_kind"),TEXT("native_lod0_linear_blend_skinning_v1"));
        Result->SetStringField(TEXT("skin_local_coordinates"),TEXT("inverse reference bone matrix applied to native imported position, centimetres"));
        Result->SetNumberField(TEXT("skin_weight_denominator"),65535);
    }
    Result->SetStringField(TEXT("coordinates"),TEXT("actual skinned vertices in replay actor centimetres"));
    return PoseJson(Result);
}

FString AG1ReplayActor::ApplyObjectRelativePose(const FString& PacketJson)
{
    if(!bObjectRelativePose)
        return PoseError(TEXT("Pose packet requires object_relative_pose_v2"));
    TSharedPtr<FJsonObject> Packet;
    if(!FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(PacketJson),Packet)||!Packet.IsValid())
        return PoseError(TEXT("Invalid object-relative pose packet"));
    bool bReplace=false;Packet->TryGetBoolField(TEXT("replace_existing"),bReplace);
    if(bReplace!=bObjectRelativePoseApplied)
        return PoseError(TEXT("Use a fresh sample or explicitly replace its already-applied pose packet"));
    FString Track;if (!ResolvePoseTrack(Packet, Track))
        return PoseError(TEXT("Pose packet needs a source or target track"));
    UPoseableMeshComponent* Mesh=Track==TEXT("source")?SourceSkeletalMesh:TargetSkeletalMesh;
    USkeletalMesh* Asset=Mesh?Cast<USkeletalMesh>(Mesh->GetSkinnedAsset()):nullptr;
    if(!Asset)return PoseError(TEXT("Pose packet has no native skeleton"));
    TArray<double> Shift;if(!ReadNumbers(Packet,TEXT("body_translation_cm"),3,Shift))
        return PoseError(TEXT("Pose packet body translation is missing/nonfinite"));
    const FVector Translation(Shift[0],Shift[1],Shift[2]);
    if(Translation.Size()>100.)return PoseError(TEXT("Pose packet exceeds the body placement envelope"));
    const TArray<TSharedPtr<FJsonValue>>* Values=nullptr;
    if(!Packet->TryGetArrayField(TEXT("bones"),Values)||Values->Num()>Asset->GetRefSkeleton().GetNum())
        return PoseError(TEXT("Pose packet bone rotations are missing"));
    TMap<int32,FQuat> Goals;
    for(const auto& Item:*Values)
    {
        const auto Bone=Item->AsObject();FString Name;TArray<double> Q;
        if(!Bone.IsValid()||!Bone->TryGetStringField(TEXT("name"),Name)||!ReadNumbers(Bone,TEXT("rotation_xyzw"),4,Q))
            return PoseError(TEXT("Invalid pose packet bone"));
        const int32 Index=Mesh->GetBoneIndex(FName(*Name));FQuat Rotation(Q[0],Q[1],Q[2],Q[3]);
        if(Index==INDEX_NONE||Goals.Contains(Index)||Rotation.SizeSquared()<1e-12)
            return PoseError(TEXT("Pose packet has a missing/duplicate/invalid bone: ")+Name);
        Goals.Add(Index,(Mesh->GetRelativeTransform().GetRotation().Inverse()*Rotation.GetNormalized()).GetNormalized());
    }
    const auto& Ref=Asset->GetRefSkeleton();TArray<FQuat> ComponentRotations;
    if(Goals.IsEmpty()||Ref.GetNum()!=Mesh->BoneSpaceTransforms.Num())
        return PoseError(TEXT("Pose packet is empty or the native skeleton layout changed"));
    if(bReplace&&(ObjectRelativeBaseRig!=Track||ObjectRelativeBaseLocalPose.Num()!=Mesh->BoneSpaceTransforms.Num()))
        return PoseError(TEXT("Cannot replace a pose from a different native rig or sample"));
    if(!bReplace)
    {
        ObjectRelativeBaseLocalPose=Mesh->BoneSpaceTransforms;
        ObjectRelativeBaseLocation=Mesh->GetRelativeLocation();ObjectRelativeBaseRig=Track;
    }
    else
    {
        Mesh->BoneSpaceTransforms=ObjectRelativeBaseLocalPose;
        // Replace the entire sampled base, including component placement.
        // Otherwise SceneComponent's location equality tolerance can discard
        // a micron-sized feedback correction relative to the previous packet.
        Mesh->SetRelativeLocation(ObjectRelativeBaseLocation);
    }
    ComponentRotations.SetNum(Mesh->BoneSpaceTransforms.Num());
    for(int32 Index=0;Index<Mesh->BoneSpaceTransforms.Num();++Index)
    {
        const int32 Parent=Ref.GetParentIndex(Index);
        const FQuat ParentRotation=Parent==INDEX_NONE?FQuat::Identity:ComponentRotations[Parent];
        const FQuat* Goal=Goals.Find(Index);
        ComponentRotations[Index]=Goal?*Goal:(ParentRotation*Mesh->BoneSpaceTransforms[Index].GetRotation()).GetNormalized();
        // Only anatomical rotations change. Local bone translations and scales
        // remain exactly those sampled from the original animation.
        Mesh->BoneSpaceTransforms[Index].SetRotation((ParentRotation.Inverse()*ComponentRotations[Index]).GetNormalized());
    }
    // The packet is relative to this fresh native sample, including its
    // existing ground correction. Applying it twice is rejected above.
    Mesh->SetRelativeLocation(ObjectRelativeBaseLocation+Translation);
    Mesh->MarkRefreshTransformDirty();Mesh->RefreshBoneTransforms();
    bObjectRelativePoseApplied=true;
    UpdateCameraMounts(CurrentSampleA,CurrentSampleB,CurrentBlendAlpha);
    auto Result=MakeShared<FJsonObject>();Result->SetBoolField(TEXT("applied"),true);
    Result->SetNumberField(TEXT("bones"),Goals.Num());Result->SetArrayField(TEXT("body_translation_cm"),Numbers(Translation));
    return PoseJson(Result);
}
