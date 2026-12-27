bool InstallObstacleJump()
{
    auto* Catalog = UEgoLocomotionCatalog::LoadDefault();
    auto* Source = LoadObject<UAnimSequence>(nullptr, TEXT("/Game/AutoLocomotion/Clips/jump_forward.jump_forward"));
    if (!Catalog || !Source || Catalog->GroundActions.IsEmpty() || !Catalog->GroundActions[0].Database) return false;
    const auto* Schema = Catalog->GroundActions[0].Database->Schema.Get();
    if (!Schema || Schema->GetRoledSkeletons().IsEmpty() || Source->GetSkeleton() != Schema->GetRoledSkeletons()[0].Skeleton) return false;
    const auto& Ref = Source->GetSkeleton()->GetReferenceSkeleton();
    const int32 Pelvis = Ref.FindBoneIndex(TEXT("pelvis"));
    const int32 Left = Ref.FindBoneIndex(TEXT("left_ankle")), Right = Ref.FindBoneIndex(TEXT("right_ankle"));
    if (Pelvis == INDEX_NONE || Left == INDEX_NONE || Right == INDEX_NONE) return false;
    auto Pose = [&](int32 Bone, double Time)
    {
        FTransform Result = FTransform::Identity;
        for (; Bone != INDEX_NONE; Bone = Ref.GetParentIndex(Bone))
        {
            FTransform Local;
            Source->GetBoneTransform(Local, FSkeletonPoseBoneIndex(Bone), FAnimExtractContext(Time,false), true);
            Result *= Local;
        }
        return Result;
    };
    const float Length = Source->GetPlayLength();
    const int32 Count = Source->GetDataModel()->GetNumberOfKeys();
    if (Count < 8 || Length <= 0) return false;
    const FVector Start = Pose(Pelvis,0).GetLocation();
    float Floor = TNumericLimits<float>::Max(), ApexZ = Start.Z;
    int32 Apex = 0;
    for (int32 I=0; I<Count; ++I)
    {
        const float T=Length*I/(Count-1.f);
        Floor=FMath::Min(Floor,float(FMath::Min(Pose(Left,T).GetLocation().Z,Pose(Right,T).GetLocation().Z)));
        const float Z=Pose(Pelvis,T).GetLocation().Z;
        if(Z>ApexZ){ApexZ=Z;Apex=I;}
    }
    int32 Land=INDEX_NONE;
    for(int32 I=Apex+1; I<Count; ++I)
    {
        const float T=Length*I/(Count-1.f);
        if(FMath::Min(Pose(Left,T).GetLocation().Z,Pose(Right,T).GetLocation().Z)<=Floor+3.f){Land=I;break;}
    }
    if(Land==INDEX_NONE || Land>=Count-2)return false;
    FEgoObstacleJump Action;
    Action.LandingTime=Length*Land/(Count-1.f);
    const FVector Landing=Pose(Pelvis,Action.LandingTime).GetLocation();
    Action.Distance=FVector::Dist2D(Start,Landing);
    for(int32 I=1;I<Land;++I)
    {
        const float U=float(I)/Land;
        Action.Height=FMath::Max(Action.Height,float(Pose(Pelvis,Length*I/(Count-1.f)).GetLocation().Z)-FMath::Lerp(float(Start.Z),float(Landing.Z),U));
    }
    if(Action.Height<5.f || Action.Distance<50.f)return false;
    const FString Name(TEXT("jump_forward_InPlace")), Package(TEXT("/Game/AutoLocomotion/Adapted/jump_forward_InPlace"));
    auto* Clip=LoadObject<UAnimSequence>(nullptr,*(Package+TEXT(".")+Name));
    if(!Clip)
    { Clip=CastChecked<UAnimSequence>(StaticDuplicateObject(Source,CreatePackage(*Package),FName(*Name))); FAssetRegistryModule::AssetCreated(Clip); }
    TArray<FVector3f> Positions,Scales; TArray<FQuat4f> Rotations;
    for(int32 I=0;I<Count;++I)
    {
        const float T=Length*I/(Count-1.f);
        const FTransform Parent=Pose(Ref.GetParentIndex(Pelvis),T);
        FTransform Local;
        Source->GetBoneTransform(Local,FSkeletonPoseBoneIndex(Pelvis),FAnimExtractContext(T,false),true);
        FVector Position=(Local*Parent).GetLocation();
        // Transfer authored forward travel to CharacterMovement; keep lateral
        // sway. Recenter the initial pelvis, whose source starts 35 cm forward.
        Position.X-=Start.X;
        Position.Y=0.f;
        if(T<Action.LandingTime)
        { const float U=T/Action.LandingTime; Position.Z-=4.f*Action.Height*U*(1.f-U); }
        Positions.Add(FVector3f(Parent.InverseTransformPosition(Position)));
        Rotations.Add(FQuat4f(Local.GetRotation())); Scales.Add(FVector3f(Local.GetScale3D()));
    }
    auto& Controller=Clip->GetController();
    Controller.OpenBracket(FText::FromString(TEXT("Adapt jump_forward flight")),false);
    const bool Set=Controller.SetBoneTrackKeys(TEXT("pelvis"),Positions,Rotations,Scales,false);
    Controller.CloseBracket(false);
    if(!Set)return false;
    Clip->bLoop=false; Clip->PostEditChange(); if(!Save(Clip))return false;
    auto* Database=Asset<UPoseSearchDatabase>(TEXT("PSD_jump_forward"));
    Database->Schema=Schema; Database->PoseSearchMode=EPoseSearchMode::BruteForce;
    Database->ExcludeFromDatabaseParameters=FFloatInterval(0,0);
    for(int32 I=Database->GetNumAnimationAssets()-1;I>=0;--I)Database->RemoveAnimationAssetAt(I);
    FPoseSearchDatabaseAnimationAsset Entry; Entry.AnimAsset=Clip; Database->AddAnimationAsset(Entry);
    using namespace UE::PoseSearch;
    if(FAsyncPoseSearchDatabasesManagement::RequestAsyncBuildIndex(Database,ERequestAsyncBuildFlag::NewRequest|ERequestAsyncBuildFlag::WaitForCompletion)!=EAsyncBuildIndexResult::Success || !Save(Database))return false;
    Action.Animation=Clip; Action.Database=Database; Catalog->ObstacleJump=Action;
    if(!Save(Catalog))return false;
    UE_LOG(LogTemp,Display,TEXT("JUMP_FORWARD_INSTALL_OK landing=%.3f height=%.3f distance=%.3f"),Action.LandingTime,Action.Height,Action.Distance);
    return true;
}
