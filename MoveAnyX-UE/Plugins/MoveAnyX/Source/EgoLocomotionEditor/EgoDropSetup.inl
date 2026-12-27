bool InstallDropRail()
{
    auto* Catalog=UEgoLocomotionCatalog::LoadDefault();
    auto* Source=LoadObject<UAnimSequence>(nullptr,TEXT("/Game/AutoLocomotion/Clips/jump_down_rail.jump_down_rail"));
    if(!Catalog || !Source || Catalog->GroundActions.IsEmpty())return false;
    const auto* Schema=Catalog->GroundActions[0].Database->Schema.Get();
    const auto& Ref=Source->GetSkeleton()->GetReferenceSkeleton();
    auto Raw=[&](FName Name,float T)
    {
        FTransform P=FTransform::Identity;
        for(int32 B=Ref.FindBoneIndex(Name);B!=INDEX_NONE;B=Ref.GetParentIndex(B))
        {FTransform Local;Source->GetBoneTransform(Local,FSkeletonPoseBoneIndex(B),FAnimExtractContext(double(T),false),true);P*=Local;}
        return P;
    };
    constexpr float Begin=.2f,Takeoff=.8f,Release=1.32f,Land=1.6f,End=2.3f;
    const auto Rate=Source->GetDataModel()->GetFrameRate();const int32 Frames=FMath::RoundToInt((End-Begin)*Rate.AsDecimal());
    const float Upper=FMath::Min(Raw(TEXT("left_foot"),Begin).GetLocation().Z,Raw(TEXT("right_foot"),Begin).GetLocation().Z)-2.5f;
    const float Lower=FMath::Min(Raw(TEXT("left_foot"),Land).GetLocation().Z,Raw(TEXT("right_foot"),Land).GetLocation().Z)-2.5f;
    auto* Profile=Asset<UEgoDropProfile>(TEXT("DA_jump_down_rail"));
    for(bool Ground:{false,true})
    {
        FEgoDropAction A;A.GroundSupport=Ground;A.MaxHandCorrection=Ground?25.f:18.f;A.TakeoffTime=Takeoff-Begin;A.ReleaseTime=Release-Begin;A.LandingTime=Land-Begin;A.Duration=Frames/Rate.AsDecimal();
        A.ReferenceDrop=Upper-Lower;A.LaunchHeight=12;
        auto& H=A.SupportHand;H.Enter=.22f;H.Plant=.55f;H.Release=.92f;H.Exit=A.ReleaseTime;
        const FTransform RawWrist=Raw(TEXT("left_wrist"),1.f);
        const FVector Along=(Raw(TEXT("left_middle1"),1.f).GetLocation()-RawWrist.GetLocation()).GetSafeNormal();
        // On this SMPL skeleton cross(distal, index-pinky) points out of the
        // LEFT hand's back. Match the palmar convention used by vault_box;
        // otherwise alignment faithfully plants the back of the hand.
        const FVector Normal=-FVector::CrossProduct(Along,Raw(TEXT("left_index1"),1.f).GetLocation()-Raw(TEXT("left_pinky1"),1.f).GetLocation()).GetSafeNormal();
        // Both variants plant the palm on an upward-facing real surface. The
        // source grip has fingers pointing down; rotate the palm, never the rail.
        const FQuat Align=FQuat::FindBetweenNormals(Normal,-FVector::UpVector);
        H.Rotation=(Align*RawWrist.GetRotation()).GetNormalized();A.PalmNormal=RawWrist.GetRotation().UnrotateVector(Normal);
        H.PalmOffset=RawWrist.InverseTransformVectorNoScale((Raw(TEXT("left_middle1"),1.f).GetLocation()-RawWrist.GetLocation())*.6f+Normal*2.5f);
        A.SupportHeight=Ground?0.f:43.f;
        const FVector Palm(RawWrist.GetLocation().X,RawWrist.GetLocation().Y-(Ground?12.f:0.f),Upper+A.SupportHeight+1.f);
        FVector WristGoal=Palm-H.Rotation.RotateVector(H.PalmOffset);
        TMap<int32,TArray<FTransform>> Cache;
        auto Pose=[&](float T)->const TArray<FTransform>&
        {
            const int32 Key=FMath::RoundToInt(T*120000);if(auto* Found=Cache.Find(Key))return *Found;
            TArray<FTransform> Local,World;Local.SetNum(Ref.GetNum());World.SetNum(Ref.GetNum());
            for(int32 B=0;B<Ref.GetNum();++B)
            {Source->GetBoneTransform(Local[B],FSkeletonPoseBoneIndex(B),FAnimExtractContext(double(T),false),true);const int32 P=Ref.GetParentIndex(B);World[B]=P<0?Local[B]:Local[B]*World[P];}
            const auto Before=World;
            auto Smooth=[](float X){X=FMath::Clamp(X,0.f,1.f);return X*X*(3-2*X);};
            {
                // Crouch before planting on the platform. Preserve takeoff feet
                // by leg IK; recover the torso gradually after hand release.
                const float W=Smooth((T-.3f)/.35f)*(1-Smooth((T-1.22f)/.33f));
                const float Lowering=Ground?49.f:3.f*Smooth((T-.95f)/.13f);
                for(auto& B:World)B.AddToTranslation(FVector(0,Ground?-40.f*W*(1-Smooth((T-1.f)/.25f)):-12.f*Smooth((T-.65f)/.12f)*(1-Smooth((T-.95f)/.25f)),-Lowering*W));
                const int32 Spine=Ref.FindBoneIndex(TEXT("spine1"));const FVector Pivot=World[Spine].GetLocation();
                const FQuat Lean(FVector::ForwardVector,FMath::DegreesToRadians(Ground?-40.f:-50.f)*W);
                for(int32 B=Spine;B<Ref.GetNum();++B)for(int32 Parent=B;Parent>=0;Parent=Ref.GetParentIndex(Parent))if(Parent==Spine)
                {World[B].SetLocation(Pivot+Lean.RotateVector(World[B].GetLocation()-Pivot));World[B].SetRotation(Lean*World[B].GetRotation());break;}
                for(int32 I=0;I<2;++I)
                {
                    const int32 Ankle=Ref.FindBoneIndex(I==0?TEXT("left_ankle"):TEXT("right_ankle")),Knee=Ref.GetParentIndex(Ankle),Hip=Ref.GetParentIndex(Knee);
                    FVector Goal=Before[Ankle].GetLocation();Goal.Z-=Lowering*W*Smooth((T-Takeoff)/.2f);
                    Goal.Z+=3.f*Smooth((T-1.38f)/.07f)*(1-Smooth((T-1.58f)/.02f));
                    const int32 Foot=Ref.FindBoneIndex(I==0?TEXT("left_foot"):TEXT("right_foot"));
                    const float Floor=T<Land && Before[Foot].GetLocation().Y<RawWrist.GetLocation().Y+24?Upper:Lower;
                    Goal.Z+=FMath::Max(0.f,FMath::Max(float(Floor+4-Goal.Z),float(Floor+2.5f-(Goal.Z+Before[Foot].GetLocation().Z-Before[Ankle].GetLocation().Z))));
                    const FVector Pole=Before[Knee].GetLocation()+(Before[Knee].GetLocation()-(Before[Hip].GetLocation()+Before[Ankle].GetLocation())*.5f).GetSafeNormal()*30;

                    AnimationCore::SolveTwoBoneIK(World[Hip],World[Knee],World[Ankle],Pole,Goal,false,1.,1.);World[Ankle].SetRotation(Before[Ankle].GetRotation());
                    for(int32 B=Hip+1;B<Ref.GetNum();++B)if(B!=Knee && B!=Ankle)for(int32 P=Ref.GetParentIndex(B);P>=0;P=Ref.GetParentIndex(P))if(P==Hip)
                    {World[B]=Local[B]*World[Ref.GetParentIndex(B)];break;}
                }
            }
            const int32 Wrist=Ref.FindBoneIndex(TEXT("left_wrist")),Elbow=Ref.GetParentIndex(Wrist),Shoulder=Ref.GetParentIndex(Elbow);
            const float Weight=Smooth((T-Begin-H.Enter)/(H.Plant-H.Enter))*(1-Smooth((T-Begin-H.Exit)/.2f));
            if(T-Begin>.08f && T-Begin<H.Exit+.2f)
            {
                // Establish fingertip clearance before the wrist finishes
                // unrolling; rail edges otherwise catch a rotating fingertip.
                const float LetGo=Smooth((T-Begin-H.Release)/(H.Exit-H.Release));
                FVector Goal;
                FQuat Rotation;
                if(T-Begin<=H.Plant)
                {
                    // One continuous palm trajectory, seeded before body adaptation
                    // starts. Do not chase the descending source wrist every frame.
                    constexpr float ReachBegin=.08f;
                    const float Duration=H.Plant-ReachBegin;
                    const float U=FMath::Clamp((T-Begin-ReachBegin)/Duration,0.f,1.f);
                    const FTransform Seed=Raw(TEXT("left_wrist"),Begin+ReachBegin);
                    const FVector StartPalm=Seed.GetLocation()+Seed.GetRotation().RotateVector(H.PalmOffset);
                    // PalmOffset is already measured in centimetres. The imported root
                    // carries scale 100; do not apply that import scale a second time.
                    auto RawPalm=[&](float Time){const auto V=Raw(TEXT("left_wrist"),Time);return V.GetLocation()+V.GetRotation().RotateVector(H.PalmOffset);};
                    const FVector Velocity=(RawPalm(Begin+ReachBegin+.01f)-RawPalm(Begin+ReachBegin-.01f))/.02f;
                    const FVector Tangent=(Velocity*Duration).GetClampedToMaxSize(FVector::Dist(StartPalm,Palm));
                    const float U2=U*U,U3=U2*U;
                    // Keep the source entry velocity and target, without an added
                    // high clearance arc or any extra torso/pelvis compensation.
                    const FVector ReachPalm=(2*U3-3*U2+1)*StartPalm+(U3-2*U2+U)*Tangent+(-2*U3+3*U2)*Palm;
                    Rotation=FQuat::Slerp(Seed.GetRotation(),H.Rotation,Smooth(U)).GetNormalized();
                    Goal=ReachPalm-Rotation.RotateVector(H.PalmOffset);
                }
                else
                {
                    const FVector Lift(0,H.PalmOffset.Size()*1.5f*LetGo,22.f*Smooth((T-Begin-H.Release)/((H.Exit-H.Release)*.7f)));
                    Goal=FMath::Lerp(World[Wrist].GetLocation(),WristGoal+Lift,Weight);
                    const float RotationWeight=1-Smooth((T-Begin-H.Release)/(H.Exit-H.Release));
                    Rotation=FQuat::Slerp(World[Wrist].GetRotation(),H.Rotation,RotationWeight).GetNormalized();
                }
                const FVector Pole=World[Elbow].GetLocation()+(World[Elbow].GetLocation()-(World[Shoulder].GetLocation()+World[Wrist].GetLocation())*.5f).GetSafeNormal()*30;
                AnimationCore::SolveTwoBoneIK(World[Shoulder],World[Elbow],World[Wrist],Pole,Goal,false,1.,1.);World[Wrist].SetRotation(Rotation);
                for(int32 B=Shoulder+1;B<Ref.GetNum();++B)if(B!=Elbow && B!=Wrist)for(int32 P=Ref.GetParentIndex(B);P>=0;P=Ref.GetParentIndex(P))if(P==Shoulder)
                {World[B]=Local[B]*World[Ref.GetParentIndex(B)];break;}
            }
            return Cache.Add(Key,MoveTemp(World));
        };
        // Align the planted fingers with the adapted forearm's average
        // projection onto the support plane. Flattening the source grip's
        // palm normal alone leaves an arbitrary sideways wrist bend. Refit
        // twice because changing palm heading also moves the wrist pivot.
        for(int32 Pass=0;Pass<2;++Pass)
        {
            FVector Preferred=FVector::ZeroVector;
            const int32 Wrist=Ref.FindBoneIndex(TEXT("left_wrist")),Elbow=Ref.GetParentIndex(Wrist);
            for(float U:{.1f,.4f,.7f})
            {
                const auto& P=Pose(Begin+FMath::Lerp(H.Plant,H.Release,U));
                Preferred+=FVector::VectorPlaneProject(P[Wrist].GetLocation()-P[Elbow].GetLocation(),FVector::UpVector).GetSafeNormal();
            }
            if(!Preferred.Normalize())break;
            const FVector Current=FVector::VectorPlaneProject(H.Rotation.RotateVector(RawWrist.GetRotation().UnrotateVector(Along)),FVector::UpVector).GetSafeNormal();
            const float Yaw=FMath::Atan2(FVector::CrossProduct(Current,Preferred).Z,FVector::DotProduct(Current,Preferred));
            H.Rotation=(FQuat(FVector::UpVector,Yaw)*H.Rotation).GetNormalized();
            WristGoal=Palm-H.Rotation.RotateVector(H.PalmOffset);Cache.Reset();
        }
        const int32 Pelvis=Ref.FindBoneIndex(TEXT("pelvis"));
        const FVector Start=Pose(Begin)[Pelvis].GetLocation(),Launch=Pose(Takeoff)[Pelvis].GetLocation(),ReleaseP=Pose(Release)[Pelvis].GetLocation(),Landing=Pose(Land)[Pelvis].GetLocation();
        A.PelvisHeight=Start.Z-Upper;A.PreparationDistance=FMath::Max(0.f,float(Launch.Y-Start.Y));A.FlightDistance=Landing.Y-Launch.Y;
        A.ReleaseVelocityZ=FMath::Min(-20.f,float((Pose(Release+.01f)[Pelvis].GetLocation().Z-Pose(Release-.01f)[Pelvis].GetLocation().Z)/.02f));
        const float ReleaseZ=ReleaseP.Z-Start.Z,EndZ=-A.ReferenceDrop;
        const float Flight=(A.ReleaseVelocityZ+FMath::Sqrt(FMath::Square(A.ReleaseVelocityZ)+1960*(ReleaseZ-EndZ)))/980;
        auto Travel=[&](float T)
        {
            if(T<=A.ReleaseTime)return Pose(Begin+T)[Pelvis].GetLocation()-Start;
            if(T>=A.LandingTime)return FVector(Landing.X-Start.X,Landing.Y-Start.Y,EndZ);
            const float U=(T-A.ReleaseTime)/(A.LandingTime-A.ReleaseTime),Tau=U*Flight;
            return FVector(FMath::Lerp(ReleaseP.X,Landing.X,U)-Start.X,FMath::Lerp(ReleaseP.Y,Landing.Y,U)-Start.Y,ReleaseZ+A.ReleaseVelocityZ*Tau-490*Tau*Tau);
        };
        const FString Stem=Ground?TEXT("jump_down_ground"):TEXT("jump_down_rail"),Name=Stem+TEXT("_InPlace"),Package=TEXT("/Game/AutoLocomotion/Adapted/")+Name;
        auto* Clip=LoadObject<UAnimSequence>(nullptr,*(Package+TEXT(".")+Name));
        if(!Clip){Clip=CastChecked<UAnimSequence>(StaticDuplicateObject(Source,CreatePackage(*Package),FName(*Name)));FAssetRegistryModule::AssetCreated(Clip);}
        auto& Controller=Clip->GetController();Controller.OpenBracket(FText::FromString(TEXT("Adapt drop surface support")),false);Controller.SetNumberOfFrames(FFrameNumber(Frames),false);
        for(int32 B=0;B<Ref.GetNum();++B)
        {
            TArray<FVector3f> P,S;TArray<FQuat4f> Q;
            for(int32 I=0;I<=Frames;++I)
            {
                const float T=float(I)/Rate.AsDecimal();const auto& World=Pose(Begin+T);FTransform Bone=World[B];const int32 Parent=Ref.GetParentIndex(B);
                if(B==Pelvis)Bone.AddToTranslation(-FVector(Start.X,Start.Y,Upper)-Travel(T));
                FTransform Local=Parent<0?Bone:Bone.GetRelativeTransform(World[Parent]);
                P.Add(FVector3f(Local.GetLocation()));Q.Add(FQuat4f(Local.GetRotation()));S.Add(FVector3f(Local.GetScale3D()));
            }
            if(!Controller.SetBoneTrackKeys(Ref.GetBoneName(B),P,Q,S,false)){Controller.CloseBracket(false);return false;}
        }
        Controller.CloseBracket(false);Clip->bLoop=false;Clip->PostEditChange();if(!Save(Clip))return false;
        A.Bones={TEXT("pelvis"),TEXT("spine3"),TEXT("head"),TEXT("left_knee"),TEXT("right_knee"),TEXT("left_ankle"),TEXT("right_ankle"),TEXT("left_foot"),TEXT("right_foot"),TEXT("left_wrist"),TEXT("right_wrist"),TEXT("left_shoulder"),TEXT("left_elbow"),TEXT("right_shoulder"),TEXT("right_elbow"),TEXT("left_hip"),TEXT("right_hip"),TEXT("left_index1"),TEXT("left_index3"),TEXT("left_middle1"),TEXT("left_middle3"),TEXT("left_ring1"),TEXT("left_ring3"),TEXT("left_pinky1"),TEXT("left_pinky3"),TEXT("left_thumb3")};
        A.Radii={10,10,9,5,5,4,4,2.5f,2.5f,2,2,5,3,5,3,6,6,1,1,1,1,1,1,1,1,1};
        for(int32 I=0;I<=Frames*4;++I)
        {
            const float T=A.Duration*I/(Frames*4);FEgoVaultPose Sample;Sample.Travel=Travel(T);
            for(FName Bone:A.Bones)
            {
                FTransform P=FTransform::Identity;
                for(int32 B=Ref.FindBoneIndex(Bone);B!=INDEX_NONE;B=Ref.GetParentIndex(B))
                {FTransform Local;Clip->GetBoneTransform(Local,FSkeletonPoseBoneIndex(B),FAnimExtractContext(double(T),false),true);P*=Local;}
                Sample.Body.Add(P.GetLocation());if(Bone==TEXT("left_wrist"))A.WristRotations.Add(P.GetRotation());
            }
            A.Poses.Add(Sample);
        }
        H.Wrist=WristGoal-FVector(Start.X,Start.Y,Upper);
        auto* DB=Asset<UPoseSearchDatabase>(*(TEXT("PSD_")+Stem));DB->Schema=Schema;DB->PoseSearchMode=EPoseSearchMode::BruteForce;DB->ExcludeFromDatabaseParameters=FFloatInterval(0,0);
        for(int32 I=DB->GetNumAnimationAssets()-1;I>=0;--I)DB->RemoveAnimationAssetAt(I);
        FPoseSearchDatabaseAnimationAsset Entry;Entry.AnimAsset=Clip;DB->AddAnimationAsset(Entry);
        using namespace UE::PoseSearch;
        if(FAsyncPoseSearchDatabasesManagement::RequestAsyncBuildIndex(DB,ERequestAsyncBuildFlag::NewRequest|ERequestAsyncBuildFlag::WaitForCompletion)!=EAsyncBuildIndexResult::Success || !Save(DB))return false;
        A.Animation=Clip;A.Database=DB;if(!A.IsValid())return false;
        if(Ground)Profile->GroundAction=A;else Profile->Action=A;
        UE_LOG(LogTemp,Display,TEXT("DROP_VARIANT_READY ground=%d support=%.2f releaseZ=%.2f velocity=%.2f"),Ground,A.SupportHeight,ReleaseZ,A.ReleaseVelocityZ);
    }
    if(!Save(Profile))return false;Catalog->DropProfile=Profile;if(!Save(Catalog))return false;
    UE_LOG(LogTemp,Display,TEXT("DROP_INSTALL_OK rail and ground contacts"));return true;
}
