static bool ExportVaultSource(const FString& Output)
{
    if (IFileManager::Get().FileExists(*Output))
    {
        UE_LOG(LogTemp, Error, TEXT("Vault source output already exists: %s"), *Output);
        return false;
    }
    const auto* Catalog = UEgoLocomotionCatalog::LoadDefault();
    if (!Catalog || !Catalog->ActiveVault().IsValid())
    {
        UE_LOG(LogTemp, Error, TEXT("The source locomotion catalog has no valid vault action"));
        return false;
    }
    const FEgoVaultAction& Vault = Catalog->ActiveVault();
    const auto Object = MakeShared<FJsonObject>();
    Object->SetStringField(TEXT("name"), Vault.Name.ToString());
    Object->SetStringField(TEXT("animation"), Vault.Animation->GetPathName());
    Object->SetNumberField(TEXT("duration_seconds"), Vault.Duration);
    Object->SetNumberField(TEXT("reference_height_cm"), Vault.ReferenceHeight);
    Object->SetNumberField(TEXT("pelvis_height_cm"), Vault.PelvisHeight);
    TArray<TSharedPtr<FJsonValue>> Travel;
    for (const auto& Pose : Vault.Poses)
    {
        TArray<TSharedPtr<FJsonValue>> Vector;
        for (double Coordinate : {Pose.Travel.X, Pose.Travel.Y, Pose.Travel.Z})
            Vector.Add(MakeShared<FJsonValueNumber>(Coordinate));
        Travel.Add(MakeShared<FJsonValueArray>(MoveTemp(Vector)));
    }
    Object->SetArrayField(TEXT("travel_cm_y_forward"), Travel);
    TArray<TSharedPtr<FJsonValue>> Hands;
    for (const auto& Hand : Vault.Hands)
    {
        auto Phase = MakeShared<FJsonObject>();
        Phase->SetNumberField(TEXT("enter"), Hand.Enter);
        Phase->SetNumberField(TEXT("plant"), Hand.Plant);
        Phase->SetNumberField(TEXT("release"), Hand.Release);
        Phase->SetNumberField(TEXT("exit"), Hand.Exit);
        Hands.Add(MakeShared<FJsonValueObject>(Phase));
    }
    Object->SetArrayField(TEXT("hand_phases_seconds"), Hands);
    FString Json;
    if (!FJsonSerializer::Serialize(Object, TJsonWriterFactory<>::Create(&Json)) ||
        !FFileHelper::SaveStringToFile(Json, *Output, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))
    {
        UE_LOG(LogTemp, Error, TEXT("Could not export the authored vault source to %s"), *Output);
        return false;
    }
    UE_LOG(LogTemp, Display, TEXT("TERRAIN_VAULT_SOURCE %s"), *Output);
    return true;
}

bool InstallVaultTwoHand(bool Box = false)
{
    auto* Catalog = UEgoLocomotionCatalog::LoadDefault();
    auto* Source = LoadObject<UAnimSequence>(nullptr, Box ? TEXT("/Game/AutoLocomotion/Clips/vault_box.vault_box") : TEXT("/Game/AutoLocomotion/Clips/vault_two_hand.vault_two_hand"));
    auto* BP = LoadObject<UAnimBlueprint>(nullptr, *EgoLocomotionAssets::ObjectPath(EgoLocomotionAssets::BlueprintName));
    if (!Catalog || !Source || !BP || Catalog->GroundActions.IsEmpty() || !Catalog->GroundActions[0].Database) return false;
    auto* Profile=Asset<UEgoVaultProfile>(Box ? TEXT("DA_vault_box") : TEXT("DA_vault_two_hand"));
    const bool Configured=Profile->Action.IsValid();
    if(Profile->SourceAnimation)Source=Profile->SourceAnimation;
    else Profile->SourceAnimation=Source;
    const auto* Schema = Catalog->GroundActions[0].Database->Schema.Get();
    if (!Schema || Schema->GetRoledSkeletons().IsEmpty() || Source->GetSkeleton() != Schema->GetRoledSkeletons()[0].Skeleton) return false;
    const auto& Ref = Source->GetSkeleton()->GetReferenceSkeleton();
    auto RawPose = [&](FName Name, float T)
    {
        FTransform Result = FTransform::Identity;
        for (int32 Bone = Ref.FindBoneIndex(Name); Bone != INDEX_NONE; Bone = Ref.GetParentIndex(Bone))
        {
            FTransform Local;
            Source->GetBoneTransform(Local, FSkeletonPoseBoneIndex(Bone), FAnimExtractContext(double(T), false), true);
            Result *= Local;
        }
        return Result;
    };
    auto FloorLift = [&](float T)
    {
        if(!Box)return 0.f;
        float Lift=0.f;
        for(FName Bone:{FName(TEXT("left_ankle")),FName(TEXT("right_ankle")),FName(TEXT("left_foot")),FName(TEXT("right_foot"))})
            Lift=FMath::Max(Lift,float((Bone.ToString().Contains(TEXT("ankle"))?4.5:2.5)-RawPose(Bone,T).GetLocation().Z));
        return Lift;
    };
    TFunction<FTransform(FName,float)> Pose = [&](FName Name, float T)
    {
        FTransform P=RawPose(Name,T); P.AddToTranslation(FVector(0,0,FloorLift(T))); return P;
    };
    FEgoVaultAction Action;
    if(Configured)Action=Profile->Action;
    else if(Box)Action.MaxHandCorrection=18.5f;
    Action.Poses.Reset();
    // Keep the approved source intact; select its reusable traversal interval.
    Action.Name = Box ? TEXT("vault_box") : TEXT("vault_two_hand");
    const auto Rate = Source->GetDataModel()->GetFrameRate();
    const int32 SourceFrames = Source->GetDataModel()->GetNumberOfFrames();
    // UE compression requires the duration to end on its sampling grid too.
    const int32 RequestedFrames=FMath::RoundToInt(Profile->ActionEndTime*Rate.AsDecimal());
    const int32 EndFrame=FFrameRate::Snap(FFrameTime(FFrameNumber(RequestedFrames)),Rate,Source->GetSamplingFrameRate()).RoundToFrame().Value;
    const int32 Frames=Box && Profile->ActionEndTime>0 ? FMath::Clamp(EndFrame,1,SourceFrames):SourceFrames;
    Action.Duration = float(Frames / Rate.AsDecimal());
    // Clip-authored contact phases; runtime targets are found from geometry.
    // Independent left/right phases avoid pinning both hands for the whole vault.
    FEgoVaultHand Left; Left.Enter=.48f; Left.Plant=.58f; Left.Release=.64f; Left.Exit=.74f;
    FEgoVaultHand Right; Right.Enter=.55f; Right.Plant=.64f; Right.Release=.70f; Right.Exit=.80f;
    if (Box)
    {
        Left.Enter=.32f; Left.Plant=.52f; Left.Release=.60f; Left.Exit=.72f;
        Right.Enter=.36f; Right.Plant=.52f; Right.Release=.54f; Right.Exit=.62f;
    }
    if(!Configured)Action.Hands = {Left, Right};
    Action.BodyBones = {TEXT("pelvis"),TEXT("spine2"),TEXT("head"),
        TEXT("left_hip"),TEXT("left_knee"),TEXT("left_ankle"),TEXT("left_foot"),
        TEXT("right_hip"),TEXT("right_knee"),TEXT("right_ankle"),TEXT("right_foot"),
        TEXT("left_shoulder"),TEXT("left_elbow"),TEXT("left_wrist"),
        TEXT("right_shoulder"),TEXT("right_elbow"),TEXT("right_wrist")};
    Action.BodyRadii = {12,13,10, 7,6,4,2, 7,6,4,2, 6,4,2, 6,4,2};
    if(Box){Action.BodyRadii[5]=Action.BodyRadii[9]=4.5f;Action.BodyRadii[6]=Action.BodyRadii[10]=2.5f;}
    for (FName Bone : Action.BodyBones) if (Ref.FindBoneIndex(Bone) == INDEX_NONE) return false;
    for (FName Bone : {FName(TEXT("left_middle1")),FName(TEXT("right_middle1"))})
        if (Ref.FindBoneIndex(Bone) == INDEX_NONE) return false;
    if(Box)for(const TCHAR* Side:{TEXT("left_"),TEXT("right_")})
        for(const TCHAR* Digit:{TEXT("index1"),TEXT("index3"),TEXT("middle1"),TEXT("middle3"),TEXT("ring1"),TEXT("ring3"),TEXT("pinky1"),TEXT("pinky3"),TEXT("thumb3")})
        {Action.BodyBones.Add(FName(FString(Side)+Digit));Action.BodyRadii.Add(.7f);}
    const FVector Start = Pose(TEXT("pelvis"),0).GetLocation();
    const FVector End = Pose(TEXT("pelvis"),Action.Duration).GetLocation();
    const FVector CenterXY(Start.X,Start.Y,0);
    Action.PelvisHeight = Start.Z;
    Action.ReferenceHeight=0.f;
    for (int32 I=0; I<2; ++I)
    {
        auto& H = Action.Hands[I]; const float T=(H.Plant+H.Release)*.5f;
        const auto Wrist=Pose(I==0 ? TEXT("left_wrist") : TEXT("right_wrist"),T);
        const auto Hand=Pose(I==0 ? TEXT("left_middle1") : TEXT("right_middle1"),T);
        H.Wrist=Wrist.GetLocation()-CenterXY; H.Rotation=Wrist.GetRotation();
        const FVector Palm=(Hand.GetLocation()-Wrist.GetLocation())*.6f-FVector(0,0,2.f);
        H.PalmOffset=H.Rotation.UnrotateVector(Palm);
        if(Box)
        {
            const FString Side=I==0?TEXT("left_"):TEXT("right_");
            const FVector Along=(Hand.GetLocation()-Wrist.GetLocation()).GetSafeNormal();
            FVector Normal=FVector::CrossProduct(Along,Pose(FName(Side+TEXT("index1")),T).GetLocation()-Pose(FName(Side+TEXT("pinky1")),T).GetLocation()).GetSafeNormal();
            // SMPL-X's left/right metacarpal winding is mirrored. With this
            // imported skeleton, cross(distal, index-pinky) is dorsal on the
            // LEFT and palmar on the RIGHT. Validate against the visible palm
            // pads, not the same generated normal used by the IK solver.
            if(I==0)Normal=-Normal;
            Normal=FQuat(Along,FMath::DegreesToRadians(I==0?Profile->LeftPalmRollDegrees:Profile->RightPalmRollDegrees)).RotateVector(Normal);
            H.PalmNormal=Wrist.GetRotation().UnrotateVector(Normal);
            H.PalmOffset=Wrist.GetRotation().UnrotateVector((Hand.GetLocation()-Wrist.GetLocation())*.6f+Normal*(I==0?Profile->LeftPalmThickness:Profile->RightPalmThickness));
            H.Rotation=(FQuat::FindBetweenNormals(Normal,-FVector::UpVector)*Wrist.GetRotation()).GetNormalized();
        }
        Action.ReferenceHeight+=(H.Wrist+Palm).Z*.5f;
    }
    // Normalize the box clip's drifting source palms onto its initial support
    // plane, using the same non-stretching two-bone solve as runtime. This is
    // baked into BOTH rendered bone tracks and collision samples, never just
    // the collision proxy. Obstacle-relative IK still runs normally at runtime.
    TMap<int32,TArray<FTransform>> BoxPoses;
    if(Box)
    {
        Action.ReferenceHeight=Profile->SupportPlaneHeight;Action.PalmClearance=Profile->SupportClearance;
        for(auto& H:Action.Hands)H.Wrist.Y+=10.f;
        Pose = [&](FName Name,float T)
        {
            const int32 Key=FMath::RoundToInt(T*120000.f);
            auto* Existing=BoxPoses.Find(Key);
            if(!Existing)
            {
                TArray<FTransform> Local,World;Local.SetNum(Ref.GetNum());World.SetNum(Ref.GetNum());
                for(int32 B=0;B<Ref.GetNum();++B)
                {
                    Source->GetBoneTransform(Local[B],FSkeletonPoseBoneIndex(B),FAnimExtractContext(double(T),false),true);
                    const int32 Parent=Ref.GetParentIndex(B);
                    World[B]=Parent==INDEX_NONE?Local[B]:Local[B]*World[Parent];
                }
                const FVector Lift(0,0,FloorLift(T));for(auto& P:World)P.AddToTranslation(Lift);
                auto Smooth=[](float V){V=FMath::Clamp(V,0.f,1.f);return V*V*(3.f-2.f*V);};
                const float HoldBack=Profile->SupportBackwardOffset*Smooth((T-.28f)/.15f)*(1.f-Smooth((T-.63f)/.22f));
                for(auto& P:World)P.AddToTranslation(FVector(0,-HoldBack,0));
                // Lean through the spine (fixed bone lengths), rather than
                // lowering the hips into the obstacle to reach the support.
                const int32 Spine=Ref.FindBoneIndex(TEXT("spine1"));
                const FVector Pivot=World[Spine].GetLocation();
                const FQuat Lean(FVector::ForwardVector,FMath::DegreesToRadians(-Profile->SupportLeanDegrees)*Smooth((T-.30f)/.20f)*(1.f-Smooth((T-.60f)/.25f)));
                for(int32 B=Spine;B<Ref.GetNum();++B)
                    for(int32 Ancestor=B;Ancestor!=INDEX_NONE;Ancestor=Ref.GetParentIndex(Ancestor))
                        if(Ancestor==Spine)
                        {
                            World[B].SetLocation(Pivot+Lean.RotateVector(World[B].GetLocation()-Pivot));
                            World[B].SetRotation(Lean*World[B].GetRotation());break;
                        }
                const auto BeforeLegWarp=World;
                // Preserve the source pelvis; add bounded swing-foot clearance
                // with fixed bone lengths, without changing takeoff/landing.
                for(int32 I=0;I<2;++I)
                {
                    const int32 Ankle=Ref.FindBoneIndex(I==0?TEXT("left_ankle"):TEXT("right_ankle"));
                    const int32 Knee=Ref.GetParentIndex(Ankle),Hip=Ref.GetParentIndex(Knee);
                    const FVector Pole=BeforeLegWarp[Knee].GetLocation()+(BeforeLegWarp[Knee].GetLocation()-(BeforeLegWarp[Hip].GetLocation()+BeforeLegWarp[Ankle].GetLocation())*.5f).GetSafeNormal()*30.f;
                    FVector FootGoal=BeforeLegWarp[Ankle].GetLocation();
                    if(I==1)FootGoal.Z+=Profile->RightSwingLift*Smooth((T-.30f)/.18f)*(1.f-Smooth((T-.66f)/.24f));
                    else FootGoal.Z+=Profile->LeftSwingLift*Smooth((T-.40f)/.14f)*(1.f-Smooth((T-.84f)/.18f));
                    AnimationCore::SolveTwoBoneIK(World[Hip],World[Knee],World[Ankle],Pole,FootGoal,false,1.,1.);
                    World[Ankle].SetRotation(BeforeLegWarp[Ankle].GetRotation());
                    for(int32 B=Hip+1;B<Ref.GetNum();++B)
                    {
                        if(B==Knee || B==Ankle)continue;
                        for(int32 Ancestor=Ref.GetParentIndex(B);Ancestor!=INDEX_NONE;Ancestor=Ref.GetParentIndex(Ancestor))
                            if(Ancestor==Hip){World[B]=Local[B]*World[Ref.GetParentIndex(B)];break;}
                    }
                }
                for(int32 I=0;I<2;++I)
                {
                    const auto& H=Action.Hands[I];const float Weight=H.Weight(T);
                    const float Prepare=Smooth((T-H.Enter+Profile->HandPreparationLead)/FMath::Max(.01f,Profile->HandPreparationLead*.5f))*(1.f-Smooth((T-H.Exit)/FMath::Max(.01f,Profile->HandRecoveryTime)));
                    const float Orient=Prepare;

                    const int32 Wrist=Ref.FindBoneIndex(I==0?TEXT("left_wrist"):TEXT("right_wrist"));
                    const int32 Elbow=Ref.GetParentIndex(Wrist),Shoulder=Ref.GetParentIndex(Elbow);
                    FVector Palm=H.Wrist+CenterXY+H.Rotation.RotateVector(H.PalmOffset);Palm.Z=Action.ReferenceHeight+Action.PalmClearance;
                    FVector Goal=FMath::Lerp(World[Wrist].GetLocation(),Palm-H.Rotation.RotateVector(H.PalmOffset),Weight);
                    const FVector Pole=World[Elbow].GetLocation()+(World[Elbow].GetLocation()-(World[Shoulder].GetLocation()+World[Wrist].GetLocation())*.5f).GetSafeNormal()*30.f;
                    const FQuat Rotation=FQuat::Slerp(World[Wrist].GetRotation(),H.Rotation,Orient);
                    // Approach the support from above with an already flat palm.
                    // Keep fingers clear while blending into/out of the contact.
                    const FQuat Delta=Rotation*World[Wrist].GetRotation().Inverse();
                    float Lowest=Rotation.RotateVector(H.PalmOffset).Z;
                    for(int32 B=Wrist+1;B<Ref.GetNum();++B)
                        for(int32 ParentBone=Ref.GetParentIndex(B);ParentBone!=INDEX_NONE;ParentBone=Ref.GetParentIndex(ParentBone))
                            if(ParentBone==Wrist){Lowest=FMath::Min(Lowest,float(Delta.RotateVector(World[B].GetLocation()-World[Wrist].GetLocation()).Z-1.2f));break;}
                    const float ReleaseLift=Profile->HandReleaseLift*Smooth((T-H.Release)/.08f)*(1.f-Smooth((T-H.Exit)/FMath::Max(.01f,Profile->HandRecoveryTime)));
                    const float SafeZ=Action.ReferenceHeight+Action.PalmClearance-Lowest+ReleaseLift;
                    // Free fingers still need to clear the top during the turn.
                    // Fade the reference support envelope by geometric distance;
                    // runtime validates the actual obstacle/angle independently.
                    float SupportY=0;
                    for(const auto& Other:Action.Hands)SupportY+=(Other.Wrist+CenterXY+Other.Rotation.RotateVector(Other.PalmOffset)).Y*.5f;
                    const float NearSupport=1.f-Smooth((FMath::Abs(World[Wrist].GetLocation().Y-SupportY)-25.f)/35.f);
                    const float Clear=FMath::Max(Prepare,NearSupport);
                    Goal.Z=FMath::Max(Goal.Z,FMath::Lerp(Goal.Z,double(SafeZ+Action.UnplantedHandClearance*(1.f-Weight)),double(Clear)));
                    AnimationCore::SolveTwoBoneIK(World[Shoulder],World[Elbow],World[Wrist],Pole,Goal,false,1.,1.);
                    World[Wrist].SetRotation(Rotation);
                    for(int32 B=Shoulder+1;B<Ref.GetNum();++B)
                    {
                        if(B==Elbow || B==Wrist)continue;
                        for(int32 Parent=Ref.GetParentIndex(B);Parent!=INDEX_NONE;Parent=Ref.GetParentIndex(Parent))
                            if(Parent==Shoulder){World[B]=Local[B]*World[Ref.GetParentIndex(B)];break;}
                    }
                    // The authored relaxed thumb points below the palm plane.
                    // Extend it about thumb1 before contact, without stretching
                    // or lifting the whole palm away from the support surface.
                    const FString Side=I==0?TEXT("left_"):TEXT("right_");
                    const int32 Thumb=Ref.FindBoneIndex(FName(Side+TEXT("thumb1")));
                    const int32 Tip=Ref.FindBoneIndex(FName(Side+TEXT("thumb3")));
                    if(Thumb!=INDEX_NONE && Tip!=INDEX_NONE && Prepare>0.f)
                    {
                        const FVector PivotThumb=World[Thumb].GetLocation();
                        const FVector ToTip=World[Tip].GetLocation()-PivotThumb;
                        const float Length=ToTip.Size();
                        const float RequiredZ=Action.ReferenceHeight+Action.PalmClearance+Profile->ThumbTipClearance;
                        if(Length>UE_SMALL_NUMBER && World[Tip].GetLocation().Z<RequiredZ)
                        {
                            const float Up=FMath::Clamp((RequiredZ-PivotThumb.Z)/Length,-.95f,.95f);
                            const FVector Flat=FVector::VectorPlaneProject(ToTip,FVector::UpVector).GetSafeNormal();
                            const FVector Target=Flat*FMath::Sqrt(1.f-Up*Up)+FVector::UpVector*Up;
                            const FQuat Open=FQuat::Slerp(FQuat::Identity,FQuat::FindBetweenNormals(ToTip/Length,Target),Prepare);
                            for(int32 B=Thumb;B<Ref.GetNum();++B)
                                for(int32 Ancestor=B;Ancestor!=INDEX_NONE;Ancestor=Ref.GetParentIndex(Ancestor))
                                    if(Ancestor==Thumb)
                                    {
                                        World[B].SetLocation(PivotThumb+Open.RotateVector(World[B].GetLocation()-PivotThumb));
                                        World[B].SetRotation(Open*World[B].GetRotation());break;
                                    }
                        }
                    }
                }
                Existing=&BoxPoses.Add(Key,MoveTemp(World));
            }
            return (*Existing)[Ref.FindBoneIndex(Name)];
        };
    }
    if(Box)
    {
        // Orient the flat palm along the forearm's projection onto the support
        // plane; normal alignment alone can introduce sideways wrist folding.
        for(int32 Pass=0;Pass<2;++Pass)for(int32 I=0;I<2;++I)
        {
            auto& H=Action.Hands[I];const FString Side=I==0?TEXT("left_"):TEXT("right_");
            const FName W(Side+TEXT("wrist")),E(Side+TEXT("elbow")),F(Side+TEXT("middle1"));
            FVector Preferred=FVector::ZeroVector;
            for(float U:{.15f,.5f,.85f})
            {const float T=FMath::Lerp(H.Plant,H.Release,U);Preferred+=FVector::VectorPlaneProject(Pose(W,T).GetLocation()-Pose(E,T).GetLocation(),FVector::UpVector).GetSafeNormal();}
            if(!Preferred.Normalize())continue;
            const float T=(H.Plant+H.Release)*.5f;const auto RawW=RawPose(W,T);
            const FVector Along=RawW.GetRotation().UnrotateVector((RawPose(F,T).GetLocation()-RawW.GetLocation()).GetSafeNormal());
            const FVector Current=FVector::VectorPlaneProject(H.Rotation.RotateVector(Along),FVector::UpVector).GetSafeNormal();
            const float Yaw=FMath::Atan2(FVector::CrossProduct(Current,Preferred).Z,FVector::DotProduct(Current,Preferred));
            H.Rotation=(FQuat(FVector::UpVector,Yaw)*H.Rotation).GetNormalized();BoxPoses.Reset();
        }
    }
    const int32 SampleCount=FMath::CeilToInt(Action.Duration*120.f)+1;
    auto Travel = [&](float T)
    {
        FVector P=Pose(TEXT("pelvis"),T).GetLocation()-Start;
        P.Z-=(End.Z-Start.Z)*T/Action.Duration;
        return P;
    };
    for(int32 I=0;I<SampleCount;++I)
    {
        const float T=Action.Duration*I/(SampleCount-1.f);
        auto& Sample=Action.Poses.AddDefaulted_GetRef(); Sample.Travel=Travel(T);
        for(FName Bone:Action.BodyBones) Sample.Body.Add(Pose(Bone,T).GetLocation()-CenterXY);
    }
    const FString Name(Box ? TEXT("vault_box_InPlace") : TEXT("vault_two_hand_InPlace")), Package(TEXT("/Game/AutoLocomotion/Adapted/") + Name);
    auto* Clip=LoadObject<UAnimSequence>(nullptr,*(Package+TEXT(".")+Name));
    if(!Clip){Clip=CastChecked<UAnimSequence>(StaticDuplicateObject(Source,CreatePackage(*Package),FName(*Name)));FAssetRegistryModule::AssetCreated(Clip);}
    TArray<FVector3f> Positions,Scales; TArray<FQuat4f> Rotations;
    const int32 Count=Frames+1;
    const int32 Pelvis=Ref.FindBoneIndex(TEXT("pelvis")), Parent=Ref.GetParentIndex(Pelvis);
    for(int32 I=0;I<Count;++I)
    {
        const float T=Action.Duration*I/(Count-1.f);
        FTransform Local;
        Source->GetBoneTransform(Local,FSkeletonPoseBoneIndex(Pelvis),FAnimExtractContext(double(T),false),true);
        const FTransform ParentPose=Parent==INDEX_NONE ? FTransform::Identity : RawPose(Ref.GetBoneName(Parent),T);
        const FVector P=Pose(TEXT("pelvis"),T).GetLocation()-CenterXY-Travel(T);
        Positions.Add(FVector3f(ParentPose.InverseTransformPosition(P)));
        Rotations.Add(FQuat4f(Local.GetRotation())); Scales.Add(FVector3f(Local.GetScale3D()));
    }
    Clip->WaitOnExistingCompression();
    auto& Controller=Clip->GetController(); Controller.OpenBracket(FText::FromString(TEXT("Transfer vault travel to collision-aware actor movement")),false);
    Controller.SetFrameRate(Rate,false);
    if(Box)
    {
        // Rebuild every local track from the original so rerunning the installer
        // never crops an already adapted pose or stretches the source in time.
        Controller.SetNumberOfFrames(FFrameNumber(Frames),false);
        TArray<FName> TrackNames; Source->GetDataModel()->GetBoneTrackNames(TrackNames);
        for(const auto BoneName:TrackNames)
        {
            if(BoneName==TEXT("pelvis"))continue;
            TArray<FVector3f> P,S;TArray<FQuat4f> R;
            const int32 Bone=Ref.FindBoneIndex(BoneName);
            for(int32 I=0;I<Count;++I)
            {
                FTransform Local;
                const float T=float(I/Rate.AsDecimal());
                const int32 TrackParent=Ref.GetParentIndex(Bone);
                Local=TrackParent==INDEX_NONE?RawPose(BoneName,T):Pose(BoneName,T).GetRelativeTransform(Pose(Ref.GetBoneName(TrackParent),T));
                P.Add(FVector3f(Local.GetLocation()));R.Add(FQuat4f(Local.GetRotation()));S.Add(FVector3f(Local.GetScale3D()));
            }
            if(!Controller.SetBoneTrackKeys(BoneName,P,R,S,false)){Controller.CloseBracket(false);return false;}
        }
    }
    const bool Set=Controller.SetBoneTrackKeys(TEXT("pelvis"),Positions,Rotations,Scales,false); Controller.CloseBracket(false);
    if(!Set)return false;
    Clip->bLoop=false; Clip->PostEditChange(); if(!Save(Clip))return false;
    if(Box)
    {
        for(int32 I=0;I<SampleCount;++I)
        {
            const float T=Action.Duration*I/(SampleCount-1.f);
            auto& Sample=Action.Poses[I];Sample.Body.Reset();Sample.HandRotations.Reset();
            for(FName BodyName:Action.BodyBones)
            {
                FTransform P=FTransform::Identity;
                for(int32 B=Ref.FindBoneIndex(BodyName);B!=INDEX_NONE;B=Ref.GetParentIndex(B))
                {
                    FTransform Local;Clip->GetBoneTransform(Local,FSkeletonPoseBoneIndex(B),FAnimExtractContext(double(T),false),true);P*=Local;
                }
                Sample.Body.Add(P.GetLocation()+Sample.Travel);
                if(BodyName==TEXT("left_wrist") || BodyName==TEXT("right_wrist"))Sample.HandRotations.Add(P.GetRotation());
            }
        }
    }
    if(Box)
    {
        FString CSV=TEXT("time,kind");
        for(FName B:Action.BodyBones)CSV+=FString::Printf(TEXT(",%s_x,%s_y,%s_z"),*B.ToString(),*B.ToString(),*B.ToString());
        CSV+=TEXT("\n");
        for(int32 I=0;I<SampleCount;++I)
        {
            const float T=Action.Duration*I/(SampleCount-1.f);
            for(int32 Kind=0;Kind<2;++Kind)
            {
                CSV+=FString::Printf(TEXT("%.6f,%s"),T,Kind?TEXT("adapted"):TEXT("source"));
                for(int32 B=0;B<Action.BodyBones.Num();++B)
                {
                    const FVector P=Kind?Action.Poses[I].Body[B]:RawPose(Action.BodyBones[B],T).GetLocation()-CenterXY;
                    CSV+=FString::Printf(TEXT(",%.4f,%.4f,%.4f"),P.X,P.Y,P.Z);
                }
                CSV+=TEXT("\n");
            }
        }
        FFileHelper::SaveStringToFile(CSV,*(FPaths::ProjectSavedDir()/TEXT("AutoLocomotion/vault_box_calibration.csv")));
    }
    auto* DB=Asset<UPoseSearchDatabase>(Box ? TEXT("PSD_vault_box") : TEXT("PSD_vault_two_hand"));
    DB->Schema=Schema; DB->PoseSearchMode=EPoseSearchMode::BruteForce; DB->ExcludeFromDatabaseParameters=FFloatInterval(0,0);
    for(int32 I=DB->GetNumAnimationAssets()-1;I>=0;--I)DB->RemoveAnimationAssetAt(I);
    FPoseSearchDatabaseAnimationAsset Entry; Entry.AnimAsset=Clip; DB->AddAnimationAsset(Entry);
    using namespace UE::PoseSearch;
    if(FAsyncPoseSearchDatabasesManagement::RequestAsyncBuildIndex(DB,ERequestAsyncBuildFlag::NewRequest|ERequestAsyncBuildFlag::WaitForCompletion)!=EAsyncBuildIndexResult::Success || !Save(DB))return false;
    Action.Animation=Clip; Action.Database=DB;
    if(!Action.IsValid())return false;
    // Append the hand solver to this auto AnimBP only; preserve existing head/foot IK.
    TArray<UEdGraph*> Graphs; BP->GetAllGraphs(Graphs);
    UAnimGraphNode_Root* Root=nullptr; bool Exists=false;
    for(auto* Graph:Graphs)for(UEdGraphNode* Node:Graph->Nodes)
    {
        if(auto* Found=Cast<UAnimGraphNode_Root>(Node)) if(Graph->GetName()==TEXT("AnimGraph")) Root=Found;
        Exists |= Cast<UAnimGraphNode_EgoHandContact>(Node)!=nullptr;
    }
    if(!Root)return false;
    if(!Exists)
    {
        auto* Input=Root->FindPin(TEXT("Result"));
        if(!Input || Input->LinkedTo.Num()!=1)return false;
        auto* Previous=Input->LinkedTo[0]; auto* Graph=Root->GetGraph();
        auto* ToCS=NewNode<UAnimGraphNode_LocalToComponentSpace>(Graph,Root->NodePosX-600,Root->NodePosY+250);
        auto* Hands=NewNode<UAnimGraphNode_EgoHandContact>(Graph,Root->NodePosX-400,Root->NodePosY+250);
        auto* ToLocal=NewNode<UAnimGraphNode_ComponentToLocalSpace>(Graph,Root->NodePosX-200,Root->NodePosY+250);
        Input->BreakAllPinLinks();
        Previous->MakeLinkTo(ToCS->FindPinChecked(TEXT("LocalPose")));
        ToCS->FindPinChecked(TEXT("ComponentPose"))->MakeLinkTo(Hands->FindPinChecked(TEXT("ComponentPose")));
        Hands->FindPinChecked(TEXT("Pose"))->MakeLinkTo(ToLocal->FindPinChecked(TEXT("ComponentPose")));
        ToLocal->FindPinChecked(TEXT("Pose"))->MakeLinkTo(Input);
    }
    FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(BP);
    FCompilerResultsLog Results; FKismetEditorUtilities::CompileBlueprint(BP,EBlueprintCompileOptions::None,&Results);
    if(Results.NumErrors || !Save(BP))return false;
    // Preserve the previous two-hand capability before switching the active entry.
    if(Box && Catalog->Vault.IsValid() && Catalog->Vault.Name==TEXT("vault_two_hand"))
    {
        auto* TwoHand=Asset<UEgoVaultProfile>(TEXT("DA_vault_two_hand"));
        if(!TwoHand->Action.IsValid())
        {
            TwoHand->Action=Catalog->Vault;TwoHand->Action.PalmClearance=1.f;
            TwoHand->SourceAnimation=LoadObject<UAnimSequence>(nullptr,TEXT("/Game/AutoLocomotion/Clips/vault_two_hand.vault_two_hand"));
            if(!Save(TwoHand))return false;
        }
        Catalog->VaultProfiles.AddUnique(TwoHand);
    }
    Profile->Action=Action; if(!Save(Profile))return false;
    Catalog->VaultProfiles.AddUnique(Profile);Catalog->VaultProfile=Profile;
    if(!Box)Catalog->Vault=Action;
    if(!Save(Catalog))return false;
    UE_LOG(LogTemp,Display,TEXT("VAULT_INSTALL_OK clip=%s height=%.2f duration=%.3f samples=%d"),*Action.Name.ToString(),Action.ReferenceHeight,Action.Duration,SampleCount);
    return true;
}
