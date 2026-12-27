bool InstallRequestedActions()
{
    auto* Catalog = Asset<UEgoLocomotionCatalog>(TEXT("DA_LocomotionCatalog"));
    if (!Catalog || Catalog->GroundActions.IsEmpty()) return false;
    const auto* Schema = Catalog->GroundActions[0].Database->Schema.Get();
    TArray<FEgoRequestedAction> Actions;
    for (const TCHAR* RawName : {TEXT("idle_neutral"), TEXT("walk_backward"), TEXT("run_backward"), TEXT("jump_up")})
    {
        FString Name(RawName);
        auto* Source = LoadObject<UAnimSequence>(nullptr, *FString::Printf(TEXT("/Game/AutoLocomotion/Clips/%s.%s"), *Name, *Name));
        if (!Source || Source->GetSkeleton() != Schema->GetRoledSkeletons()[0].Skeleton) return false;
        const bool Jump = Name == TEXT("jump_up");
        FEgoRequestedAction Action; Action.Name = FName(*Name); Action.bJump = Jump;
        const FReferenceSkeleton& Ref = Source->GetSkeleton()->GetReferenceSkeleton();
        const int32 Pelvis = Ref.FindBoneIndex(TEXT("pelvis"));
        const int32 Left = Ref.FindBoneIndex(TEXT("left_ankle")), Right = Ref.FindBoneIndex(TEXT("right_ankle"));
        if (Pelvis == INDEX_NONE || Left == INDEX_NONE || Right == INDEX_NONE) return false;
        auto Pose = [&](int32 Bone, double Time)
        {
            FTransform Value = FTransform::Identity;
            for (; Bone != INDEX_NONE; Bone = Ref.GetParentIndex(Bone))
            {
                FTransform Local;
                Source->GetBoneTransform(Local, FSkeletonPoseBoneIndex(Bone), FAnimExtractContext(Time,false), true);
                Value *= Local;
            }
            return Value;
        };
        const float Length = Source->GetPlayLength();
        const int32 Count = Source->GetDataModel()->GetNumberOfKeys();
        if (Count < 2 || Length <= 0) return false;
        const FVector Start = Pose(Pelvis,0).GetLocation(), End = Pose(Pelvis,Length).GetLocation();
        Action.ReferenceSpeed = FVector::Dist2D(Start,End) / Length;
        if (Jump)
        {
            const float Floor = FMath::Min(Pose(Left,0).GetLocation().Z, Pose(Right,0).GetLocation().Z);
            int32 First = INDEX_NONE, Last = INDEX_NONE;
            for (int32 I=0; I<Count; ++I)
            {
                float T=Length*I/(Count-1.f);
                if (FMath::Min(Pose(Left,T).GetLocation().Z, Pose(Right,T).GetLocation().Z)>Floor+3.f)
                { if (First==INDEX_NONE) First=I; Last=I; }
            }
            if (First==INDEX_NONE || Last<=First) return false;
            Action.TakeoffTime=Length*FMath::Max(0,First-1)/(Count-1.f);
            Action.LandingTime=Length*FMath::Min(Count-1,Last+1)/(Count-1.f);
            const float Z0=Pose(Pelvis,Action.TakeoffTime).GetLocation().Z;
            const float Z1=Pose(Pelvis,Action.LandingTime).GetLocation().Z;
            for(int32 I=First;I<=Last;++I)
            {
                const float T=Length*I/(Count-1.f), U=(T-Action.TakeoffTime)/(Action.LandingTime-Action.TakeoffTime);
                Action.JumpHeight=FMath::Max(Action.JumpHeight, float(Pose(Pelvis,T).GetLocation().Z)-FMath::Lerp(Z0,Z1,U));
            }
            if (Action.JumpHeight < 5.f) return false;
        }
        const FString AdaptedName=Name+TEXT("_InPlace"), PackageName=TEXT("/Game/AutoLocomotion/Adapted/")+AdaptedName;
        auto* Clip=LoadObject<UAnimSequence>(nullptr,*(PackageName+TEXT(".")+AdaptedName));
        if (!Clip)
        { Clip=CastChecked<UAnimSequence>(StaticDuplicateObject(Source,CreatePackage(*PackageName),FName(*AdaptedName))); FAssetRegistryModule::AssetCreated(Clip); }
        TArray<FVector3f> Positions,Scales; TArray<FQuat4f> Rotations;
        for(int32 I=0;I<Count;++I)
        {
            const float T=Length*I/(Count-1.f);
            const FTransform Parent=Pose(Ref.GetParentIndex(Pelvis),T);
            FTransform Local;
            Source->GetBoneTransform(Local,FSkeletonPoseBoneIndex(Pelvis),FAnimExtractContext(T,false),true);
            FVector Position=(Local*Parent).GetLocation();
            // Preserve stride oscillation, remove only net authored travel.
            Position.X-=(End.X-Start.X)*T/Length;
            Position.Y-=(End.Y-Start.Y)*T/Length;
            if(Jump && T>Action.TakeoffTime && T<Action.LandingTime)
            { const float U=(T-Action.TakeoffTime)/(Action.LandingTime-Action.TakeoffTime); Position.Z-=4.f*Action.JumpHeight*U*(1.f-U); }
            Positions.Add(FVector3f(Parent.InverseTransformPosition(Position)));
            Rotations.Add(FQuat4f(Local.GetRotation())); Scales.Add(FVector3f(Local.GetScale3D()));
        }
        auto& Controller=Clip->GetController();
        Controller.OpenBracket(FText::FromString(TEXT("Adapt requested locomotion")),false);
        const bool Set=Controller.SetBoneTrackKeys(TEXT("pelvis"),Positions,Rotations,Scales,false);
        Controller.CloseBracket(false);
        if(!Set)return false;
        Clip->bLoop=!Jump; Clip->PostEditChange(); if(!Save(Clip))return false;
        auto* Database=Asset<UPoseSearchDatabase>(*(TEXT("PSD_")+Name));
        Database->Schema=Schema; Database->PoseSearchMode=EPoseSearchMode::BruteForce;
        Database->ExcludeFromDatabaseParameters=FFloatInterval(0,0);
        for(int32 I=Database->GetNumAnimationAssets()-1;I>=0;--I)Database->RemoveAnimationAssetAt(I);
        FPoseSearchDatabaseAnimationAsset Entry; Entry.AnimAsset=Clip; Database->AddAnimationAsset(Entry);
        using namespace UE::PoseSearch;
        if(FAsyncPoseSearchDatabasesManagement::RequestAsyncBuildIndex(Database,ERequestAsyncBuildFlag::NewRequest|ERequestAsyncBuildFlag::WaitForCompletion)!=EAsyncBuildIndexResult::Success || !Save(Database))return false;
        Action.Database=Database; Action.Animation=Clip;
        if(Name==TEXT("idle_neutral"))Catalog->IdleDatabase=Database; else Actions.Add(Action);
        UE_LOG(LogTemp,Display,TEXT("REQUESTED_ACTION %s speed=%.3f takeoff=%.3f landing=%.3f height=%.3f"),*Name,Action.ReferenceSpeed,Action.TakeoffTime,Action.LandingTime,Action.JumpHeight);
    }
    Catalog->RequestedActions=Actions;
    if(!Save(Catalog))return false;
    auto* BP=LoadObject<UBlueprint>(nullptr,TEXT("/Game/SMPLCharacter.SMPLCharacter"));
    if(!BP || !BP->SimpleConstructionScript)return false;
    UHumanoidLocomotionComponent* Template=nullptr;
    for(auto* Node:BP->SimpleConstructionScript->GetAllNodes())
        if(auto* Existing=Cast<UHumanoidLocomotionComponent>(Node->ComponentTemplate)){Template=Existing;break;}
    if(!Template)
    {
        auto* Node=BP->SimpleConstructionScript->CreateNode(UHumanoidLocomotionComponent::StaticClass(),TEXT("AutomaticLocomotion"));
        BP->SimpleConstructionScript->AddNode(Node); Template=CastChecked<UHumanoidLocomotionComponent>(Node->ComponentTemplate);
    }
    Template->AutoStart=true;
    FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(BP);
    FCompilerResultsLog Results;
    FKismetEditorUtilities::CompileBlueprint(BP,EBlueprintCompileOptions::None,&Results);
    if(Results.NumErrors || !Save(BP))return false;
    UE_LOG(LogTemp,Display,TEXT("REQUESTED_ACTIONS_INSTALL_OK"));
    return true;
}
