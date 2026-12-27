// Included after the shared graph and Pose Search feature helpers.
static bool InstallConfiguredTerrain(const FString& SpecPath)
{
    FString Text;
    TSharedPtr<FJsonObject> Spec;
    if (!FFileHelper::LoadFileToString(Text, *SpecPath)
        || !FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Spec) || !Spec)
    {
        UE_LOG(LogTemp, Error, TEXT("Could not read terrain catalog spec: %s"), *SpecPath);
        return false;
    }
    const auto Fail = [&](const FString& Error)
    {
        UE_LOG(LogTemp, Error, TEXT("Terrain catalog %s: %s"), *SpecPath, *Error);
        return false;
    };

    FString RootPath, MeshPath;
    if (!Spec->TryGetStringField(TEXT("destination"), RootPath)
        || !Spec->TryGetStringField(TEXT("mesh"), MeshPath)
        || !FPackageName::IsValidLongPackageName(RootPath))
        return Fail(TEXT("Expected destination package and mesh asset"));
    auto* Mesh = LoadObject<USkeletalMesh>(nullptr, *MeshPath);
    USkeleton* Skeleton = Mesh ? Mesh->GetSkeleton() : nullptr;
    if (!Skeleton) return Fail(TEXT("Target skeletal mesh is unavailable"));
    const FReferenceSkeleton& Ref = Mesh->GetRefSkeleton();

    FEgoStairSkeleton Rig;
    FEgoLimbBones Arms[2];
    auto ReadBone = [&](const FJsonObject& Data, const TCHAR* Field, FName& Bone)
    {
        FString Value;
        if (!Data.TryGetStringField(Field, Value)) return false;
        Bone = FName(*Value);
        return Ref.FindBoneIndex(Bone) != INDEX_NONE;
    };
    auto OrderedChain = [&](FName Root, FName Middle, FName End)
    {
        int32 A = Ref.FindBoneIndex(Root), B = Ref.FindBoneIndex(Middle), C = Ref.FindBoneIndex(End);
        auto Below = [&](int32 Bone, int32 Ancestor)
        {
            for (int32 Parent = Ref.GetParentIndex(Bone); Parent != INDEX_NONE; Parent = Ref.GetParentIndex(Parent))
                if (Parent == Ancestor) return true;
            return false;
        };
        return A != INDEX_NONE && B != INDEX_NONE && C != INDEX_NONE
            && Below(C, B) && Below(B, A);
    };
    if (!ReadBone(*Spec, TEXT("pelvis"), Rig.Pelvis)) return Fail(TEXT("Invalid pelvis role"));
    for (int32 Side = 0; Side < 2; ++Side)
    {
        const TCHAR* SideName = Side == 0 ? TEXT("left") : TEXT("right");
        const TSharedPtr<FJsonObject>* SideSpec = nullptr;
        FEgoStairLeg& Leg = Side == 0 ? Rig.Left : Rig.Right;
        FEgoLimbBones& Arm = Arms[Side];
        if (!Spec->TryGetObjectField(SideName, SideSpec)
            || !ReadBone(**SideSpec, TEXT("hip"), Leg.Hip)
            || !ReadBone(**SideSpec, TEXT("knee"), Leg.Knee)
            || !ReadBone(**SideSpec, TEXT("ankle"), Leg.Ankle)
            || !ReadBone(**SideSpec, TEXT("toe"), Leg.Toe)
            || !ReadBone(**SideSpec, TEXT("shoulder"), Arm.Proximal.BoneName)
            || !ReadBone(**SideSpec, TEXT("elbow"), Arm.Bend.BoneName)
            || !ReadBone(**SideSpec, TEXT("wrist"), Arm.Distal.BoneName)
            || !OrderedChain(Leg.Hip, Leg.Knee, Leg.Ankle)
            || !OrderedChain(Arm.Proximal.BoneName, Arm.Bend.BoneName, Arm.Distal.BoneName))
            return Fail(FString::Printf(TEXT("Invalid semantic limb chain on %s"), SideName));
    }
    double SoleDepth = 0.0, ToeExtension = 0.0, WalkSpeed = 0.0;
    if (!Spec->TryGetNumberField(TEXT("sole_depth_cm"), SoleDepth) || !FMath::IsFinite(SoleDepth) || SoleDepth < 0.0
        || !Spec->TryGetNumberField(TEXT("toe_extension_cm"), ToeExtension) || !FMath::IsFinite(ToeExtension) || ToeExtension < 0.0
        || !Spec->TryGetNumberField(TEXT("walk_speed_cm_s"), WalkSpeed) || !FMath::IsFinite(WalkSpeed) || WalkSpeed <= 0.0)
        return Fail(TEXT("A positive walk speed and nonnegative sole dimensions are required"));
    Rig.SoleDepthCm = SoleDepth;
    Rig.ForefootExtensionCm = ToeExtension;
    // Use the actual skinned sole for generated rigs. Legacy catalogs retain
    // their calibrated ankle-local geometry in the original asset.
    Rig.SoleEnvelopeCm.Reset();
    Rig.RearHeelEnvelopeCm.Reset();

    auto ReadSequence = [&](const FJsonObject& Data, const FString& Key)
    {
        FString Path;
        if (!Data.TryGetStringField(Key, Path)) return static_cast<UAnimSequence*>(nullptr);
        UAnimSequence* Sequence = LoadObject<UAnimSequence>(nullptr, *Path);
        return Sequence && Sequence->GetSkeleton() == Skeleton && Sequence->GetPlayLength() > 0.0f
            ? Sequence : nullptr;
    };
    auto* Walk = ReadSequence(*Spec, TEXT("walk"));
    auto* Stairs = ReadSequence(*Spec, TEXT("stairs"));
    auto* Idle = ReadSequence(*Spec, TEXT("idle"));
    if (!Walk || !Stairs || !Idle) return Fail(TEXT("Walk, stair and idle must use the target skeleton"));
    if (!Walk->bLoop || !Stairs->bLoop || !Idle->bLoop) return Fail(TEXT("Continuous terrain gait clips must loop"));
    if (!Stairs->HasCurveData(TEXT("footplant_l"), false) || !Stairs->HasCurveData(TEXT("footplant_r"), false))
        return Fail(TEXT("Stairs must carry both support curves"));

    // Keep the imported skeleton's local transforms. Derive its mesh mount
    // from the skinned sole in the configured idle pose and the actor capsule.
    const FReferenceSkeleton& Animated = Skeleton->GetReferenceSkeleton();
    TArray<FTransform> IdleComponentPose;
    for (int32 Bone = 0; Bone < Animated.GetNum(); ++Bone)
    {
        FTransform Local;
        Idle->GetBoneTransform(Local, FSkeletonPoseBoneIndex(Bone), FAnimExtractContext(0.0, false), true);
        const int32 Parent = Animated.GetParentIndex(Bone);
        IdleComponentPose.Add(Parent == INDEX_NONE ? Local : Local * IdleComponentPose[Parent]);
    }
    TArray<FVector> IdleSolePoints;
    for (FName Foot : {Rig.Left.Ankle, Rig.Right.Ankle})
    {
        const auto Samples = NavigationFootLock::BuildSoleSamples(*Mesh, Foot);
        if (Samples.IsEmpty()) return Fail(FString::Printf(TEXT("No skinned points for foot role %s"), *Foot.ToString()));
        for (const auto& Sample : Samples)
        {
            FVector Point = FVector::ZeroVector;
            float Weight = 0.f;
            for (const auto& Influence : Sample.Weights)
            {
                const int32 Bone = Animated.FindBoneIndex(Influence.Bone);
                if (Bone == INDEX_NONE) return Fail(TEXT("Sole skin weights reference an unanimated bone"));
                Point += IdleComponentPose[Bone].TransformPosition(Influence.Local) * Influence.Weight;
                Weight += Influence.Weight;
            }
            if (Weight > KINDA_SMALL_NUMBER) IdleSolePoints.Add(Point / Weight);
        }
    }

    UPackage* BlueprintPackage = nullptr;
    const FName BlueprintName = TEXT("ABP_Terrain");
    const auto NewPackage = [&](const TCHAR* Name)
    {
        const FString PackagePath = RootPath / Name;
        if (FPackageName::DoesPackageExist(PackagePath) || FindPackage(nullptr, *PackagePath))
            return static_cast<UPackage*>(nullptr);
        return CreatePackage(*PackagePath);
    };
    auto* SchemaPackage = NewPackage(TEXT("PSS_Terrain"));
    BlueprintPackage = NewPackage(*BlueprintName.ToString());
    if (!SchemaPackage || !BlueprintPackage)
        return Fail(TEXT("Use a fresh destination package namespace"));

    auto* Schema = NewObject<UPoseSearchSchema>(SchemaPackage, TEXT("PSS_Terrain"), RF_Public | RF_Standalone);
    Schema->AddSkeleton(Skeleton);
    AddPelvisRelativeFoot(Schema, Rig.Left.Ankle, 1.f, NAME_None, Rig.Pelvis);
    AddPelvisRelativeFoot(Schema, Rig.Right.Ankle, 1.f, NAME_None, Rig.Pelvis);
    Schema->PostEditChange();
    FAssetRegistryModule::AssetCreated(Schema);

    const auto MakeDatabase = [&](const TCHAR* Name, UAnimSequence* Sequence) -> UPoseSearchDatabase*
    {
        UPackage* Package = NewPackage(Name);
        if (!Package || !Sequence) return nullptr;
        auto* Database = NewObject<UPoseSearchDatabase>(Package, FName(Name), RF_Public | RF_Standalone);
        Database->Schema = Schema;
        Database->PoseSearchMode = EPoseSearchMode::BruteForce;
        Database->ExcludeFromDatabaseParameters = FFloatInterval(0.f, 0.f);
        FPoseSearchDatabaseAnimationAsset Entry;
        Entry.AnimAsset = Sequence;
        Database->AddAnimationAsset(Entry);
        using namespace UE::PoseSearch;
        if (FAsyncPoseSearchDatabasesManagement::RequestAsyncBuildIndex(Database,
            ERequestAsyncBuildFlag::NewRequest | ERequestAsyncBuildFlag::WaitForCompletion) != EAsyncBuildIndexResult::Success)
            return nullptr;
        FAssetRegistryModule::AssetCreated(Database);
        return Database;
    };
    auto* GroundDB = MakeDatabase(TEXT("PSD_Ground"), Walk);
    auto* StairDB = MakeDatabase(TEXT("PSD_Stairs"), Stairs);
    auto* IdleDB = MakeDatabase(TEXT("PSD_Idle"), Idle);
    if (!GroundDB || !StairDB || !IdleDB) return Fail(TEXT("Could not index target gait sequences"));

    auto* Factory = NewObject<UAnimBlueprintFactory>();
    Factory->ParentClass = UEgoTerrainAnimInstance::StaticClass();
    Factory->TargetSkeleton = Skeleton;
    Factory->PreviewSkeletalMesh = Mesh;
    auto* Blueprint = Cast<UAnimBlueprint>(Factory->FactoryCreateNew(UAnimBlueprint::StaticClass(),
        BlueprintPackage, BlueprintName, RF_Public | RF_Standalone, nullptr, GWarn));
    if (!Blueprint) return Fail(TEXT("Could not create a terrain animation blueprint"));
    TArray<UEdGraph*> Graphs;
    Blueprint->GetAllGraphs(Graphs);
    UAnimGraphNode_Root* Output = nullptr;
    for (UEdGraph* Graph : Graphs)
        for (UEdGraphNode* Node : Graph->Nodes)
            if (auto* Root = Cast<UAnimGraphNode_Root>(Node)) Output = Root;
    if (!Output) return Fail(TEXT("Terrain animation blueprint has no output"));
    auto* Graph = Output->GetGraph();
    auto* Match = NewNode<UAnimGraphNode_MotionMatching>(Graph, -1320, 0);
    auto* History = NewNode<UAnimGraphNode_PoseSearchHistoryCollector>(Graph, -1080, 0);
    auto* ToCS = NewNode<UAnimGraphNode_LocalToComponentSpace>(Graph, -860, 0);
    auto* Feet = NewNode<UAnimGraphNode_EgoTerrainFeet>(Graph, -660, 0);
    auto* Hands = NewNode<UAnimGraphNode_EgoHandContact>(Graph, -440, 0);
    auto* ToLocal = NewNode<UAnimGraphNode_ComponentToLocalSpace>(Graph, -220, 0);
    auto* MatchingProperty = FindFProperty<FStructProperty>(Match->GetClass(), TEXT("Node"));
    auto* HistoryProperty = FindFProperty<FStructProperty>(History->GetClass(), TEXT("Node"));
    if (!MatchingProperty || !HistoryProperty) return Fail(TEXT("Required Pose Search nodes are unavailable"));
    void* Matching = MatchingProperty->ContainerPtrToValuePtr<void>(Match);
    auto* DBProperty = FindFProperty<FObjectPropertyBase>(MatchingProperty->Struct, TEXT("Database"));
    if (!DBProperty) return Fail(TEXT("Motion Matching database input is unavailable"));
    DBProperty->SetObjectPropertyValue_InContainer(Matching, GroundDB);
    Match->ReconstructNode();
    auto* HistoryNode = HistoryProperty->ContainerPtrToValuePtr<FAnimNode_PoseSearchHistoryCollector>(History);
    HistoryNode->bGenerateTrajectory = false;
    HistoryNode->PoseCount = 8;
    for (FName Name : {Rig.Pelvis, Rig.Left.Ankle, Rig.Right.Ankle})
    {
        FBoneReference Bone;
        Bone.BoneName = Name;
        HistoryNode->CollectedBones.Add(Bone);
    }
    Feet->Node.Pelvis.BoneName = Rig.Pelvis;
    for (int32 Side = 0; Side < 2; ++Side)
    {
        auto& Chain = Side == 0 ? Feet->Node.Left : Feet->Node.Right;
        Chain.Proximal.BoneName = Rig.Leg(Side).Hip;
        Chain.Bend.BoneName = Rig.Leg(Side).Knee;
        Chain.Distal.BoneName = Rig.Leg(Side).Ankle;
    }
    Hands->Node.Left = Arms[0];
    Hands->Node.Right = Arms[1];
    const auto Link = [](UEdGraphNode* From, const TCHAR* Out, UEdGraphNode* To, const TCHAR* In)
    {
        UEdGraphPin* Source = From->FindPin(Out, EGPD_Output);
        UEdGraphPin* Target = To->FindPin(In, EGPD_Input);
        if (!Source || !Target) return false;
        Source->MakeLinkTo(Target);
        return true;
    };
    if (!Link(Match, TEXT("Pose"), History, TEXT("Source"))
        || !Link(History, TEXT("Pose"), ToCS, TEXT("LocalPose"))
        || !Link(ToCS, TEXT("ComponentPose"), Feet, TEXT("ComponentPose"))
        || !Link(Feet, TEXT("Pose"), Hands, TEXT("ComponentPose"))
        || !Link(Hands, TEXT("Pose"), ToLocal, TEXT("ComponentPose"))
        || !Link(ToLocal, TEXT("Pose"), Output, TEXT("Result")))
        return Fail(TEXT("Could not connect the shared terrain graph"));
    FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(Blueprint);
    FCompilerResultsLog Compiler;
    FKismetEditorUtilities::CompileBlueprint(Blueprint, EBlueprintCompileOptions::None, &Compiler);
    if (Compiler.NumErrors || !Blueprint->GeneratedClass)
        return Fail(TEXT("Terrain animation blueprint failed to compile"));
    FAssetRegistryModule::AssetCreated(Blueprint);

    // Blueprint compilation can collect packages that do not yet own an asset.
    auto* CatalogPackage = NewPackage(TEXT("DA_TerrainCatalog"));
    if (!CatalogPackage) return Fail(TEXT("Use a fresh terrain catalog package"));
    auto* Catalog = NewObject<UEgoLocomotionCatalog>(CatalogPackage, TEXT("DA_TerrainCatalog"), RF_Public | RF_Standalone);
    Catalog->AnimationClass = Blueprint->GeneratedClass;
    Catalog->StairDatabase = StairDB;
    Catalog->IdleDatabase = IdleDB;
    Catalog->StairSkeleton = Rig;
    Catalog->IdleSolePoints = MoveTemp(IdleSolePoints);
    auto& Ground = Catalog->GroundActions.AddDefaulted_GetRef();
    Ground.Name = TEXT("walk_forward");
    Ground.Database = GroundDB;
    Ground.ReferenceSpeed = WalkSpeed;

    TArray<UObject*> Outputs = {Schema, GroundDB, StairDB, IdleDB, Blueprint, Catalog};
    const TSharedPtr<FJsonObject>* Turns = nullptr;
    if (Spec->TryGetObjectField(TEXT("turns"), Turns))
    {
        const auto* Source = UEgoLocomotionCatalog::LoadDefault();
        if (!Source) return Fail(TEXT("Could not resolve the source turn catalog"));
        for (const auto& SourceTurn : Source->TurnActions)
        {
            if (!(*Turns)->HasField(SourceTurn.Name.ToString())) continue;
            auto* Sequence = ReadSequence(**Turns, SourceTurn.Name.ToString());
            auto* DB = MakeDatabase(*(TEXT("PSD_") + SourceTurn.Name.ToString()), Sequence);
            if (!DB) return Fail(TEXT("Could not index a configured turn"));
            auto& Turn = Catalog->TurnActions.Add_GetRef(SourceTurn);
            Turn.Animation = Sequence;
            Turn.Database = DB;
            Outputs.Add(DB);
        }
    }
    const TSharedPtr<FJsonObject>* VaultSpec = nullptr;
    if (Spec->TryGetObjectField(TEXT("vault"), VaultSpec))
    {
        auto* VaultClip = ReadSequence(**VaultSpec, TEXT("animation"));
        const TSharedPtr<FJsonObject>* Geometry = nullptr;
        if (!VaultClip || VaultClip->bLoop || !(*VaultSpec)->TryGetObjectField(TEXT("action"), Geometry))
            return Fail(TEXT("A vault requires a nonlooping target clip and calibrated action data"));
        FEgoVaultAction Action;
        if (!FJsonObjectConverter::JsonObjectToUStruct(Geometry->ToSharedRef(), &Action))
            return Fail(TEXT("Could not read vault action data"));
        const double StandingFloor = Algo::MinElementBy(Catalog->IdleSolePoints,
            [](const FVector& Point) { return Point.Z; })->Z;
        Action.PelvisHeight -= StandingFloor;
        for (auto& Hand : Action.Hands) Hand.Wrist.Z -= StandingFloor;
        for (auto& Pose : Action.Poses)
            for (auto& Point : Pose.Body) Point.Z -= StandingFloor;
        Action.bGroundReferencedSamples = true;
        Action.Animation = VaultClip;
        Action.Database = MakeDatabase(TEXT("PSD_Vault"), VaultClip);
        if (!Action.IsValid() || !FMath::IsNearlyEqual(Action.Duration, VaultClip->GetPlayLength(), .001f))
            return Fail(TEXT("Vault geometry, hand phases and pose samples must match the target clip"));
        for (FName Bone : Action.BodyBones)
            if (Ref.FindBoneIndex(Bone) == INDEX_NONE) return Fail(TEXT("Vault body sample has an unbound bone"));
        for (int32 Side = 0; Side < Action.Legs.Num(); ++Side)
        {
            const auto& Chain = Action.Legs[Side].Chain;
            const auto& Leg = Rig.Leg(Side);
            if (Action.BodyBones[Chain.X] != Leg.Hip || Action.BodyBones[Chain.Y] != Leg.Knee ||
                Action.BodyBones[Chain.Z] != Leg.Ankle) return Fail(TEXT("Vault leg samples must match the animation graph"));
        }
        auto* VaultPackage = NewPackage(TEXT("DA_Vault"));
        if (!VaultPackage) return Fail(TEXT("Use a fresh vault profile package"));
        auto* Profile = NewObject<UEgoVaultProfile>(VaultPackage, TEXT("DA_Vault"), RF_Public | RF_Standalone);
        Profile->SourceAnimation = VaultClip;
        Profile->Action = MoveTemp(Action);
        Catalog->VaultProfile = Profile;
        Catalog->VaultProfiles.Add(Profile);
        FAssetRegistryModule::AssetCreated(Profile);
        Outputs.Add(Profile->Action.Database.Get());
        Outputs.Add(Profile);
    }
    FAssetRegistryModule::AssetCreated(Catalog);
    FString Error;
    if (!Catalog->Validate(Error)) return Fail(Error);
    for (UObject* AssetObject : Outputs)
        if (!Save(AssetObject)) return Fail(FString::Printf(TEXT("Unable to save %s"), *AssetObject->GetPathName()));
    UE_LOG(LogTemp, Display, TEXT("TERRAIN_CATALOG_INSTALLED %s"), *Catalog->GetPathName());
    return true;
}
