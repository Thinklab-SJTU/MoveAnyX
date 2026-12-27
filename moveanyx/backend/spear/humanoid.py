"""SPEAR humanoid lifecycle and animation operations."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable

from ...humanoid import AnimationRequest, AnimationStatus, AnimationStatusFuture, Humanoid, HumanoidConfig
from ..._cleanup import cleanup_all
from .config import SpearHumanoidConfig
from .conversion import animation_request_to_spear, animation_status_from_spear


class SpearHumanoidMixin:
    @staticmethod
    def _vector_xyz(value: Any) -> dict[str, float]:
        values = {str(key).lower(): item for key, item in (value or {}).items()}
        return {axis: float(values.get(axis.lower(), 0.0)) for axis in "XYZ"}

    def _get_animation_library(self) -> Any:
        if self._animation_library is None:
            self._animation_library = self.game.get_unreal_object(
                uclass="UHumanoidAnimationLibrary"
            )
        return self._animation_library

    def _resolve_humanoid_bone(self, mesh, role: str) -> str | None:
        if mesh is None:
            return None
        bone = str(self._get_interaction_library().ResolveHumanoidBone(Mesh=mesh, Role=role))
        return bone if bone and bone.casefold() != "none" else None

    def spawn_humanoid(
        self,
        config: HumanoidConfig,
        *,
        location: dict[str, float] | None = None,
        ground_location: dict[str, float] | None = None,
        rotation: dict[str, float] | None = None,
    ) -> Humanoid:
        if not isinstance(config, HumanoidConfig):
            raise TypeError(
                "config must be HumanoidConfig or a SPEAR provider subclass"
            )
        config.validate()
        spear_config = SpearHumanoidConfig.from_humanoid_config(config)
        spear_config.validate()
        if location is not None and ground_location is not None:
            raise ValueError("location and ground_location are mutually exclusive")
        uclass = self.game.unreal_service.load_class(
            uclass="AActor", name=spear_config.actor_class_path
        )
        if uclass is None:
            raise RuntimeError(f"Could not load humanoid class {spear_config.actor_class_path}")
        spawn_location = location
        if ground_location is not None:
            spawn_location = dict(ground_location)
            # The actor is moved to its exact capsule-supported height below,
            # before this frame is submitted to Unreal.
            spawn_location["Z"] = float(spawn_location.get("Z", 0.0)) + 1000.0
        actor = self.game.unreal_service.spawn_actor(
            uclass=uclass,
            location=spawn_location or {"X": 0.0, "Y": 0.0, "Z": 200.0},
            rotation=rotation or {"Pitch": 0.0, "Yaw": 0.0, "Roll": 0.0},
        )
        if actor is None:
            raise RuntimeError(f"Failed to spawn humanoid class {spear_config.actor_class_path}")
        if ground_location is not None:
            grounded = dict(ground_location)
            if spear_config.actor_class_path not in ("/Script/Engine.SkeletalMeshActor", "/Script/Engine.Actor"):
                capsule = self.game.unreal_service.get_component_by_class(
                    actor=actor, uclass="UCapsuleComponent"
                )
                if capsule is None:
                    self.game.unreal_service.destroy_actor(actor=actor)
                    raise RuntimeError("Grounded humanoid class has no capsule component")
                if spear_config.capsule_radius_cm is not None:
                    capsule.SetCapsuleRadius(
                        Radius=float(spear_config.capsule_radius_cm),
                        bUpdateOverlaps=True,
                    )
                grounded["Z"] = (
                    float(grounded.get("Z", 0.0))
                    + float(capsule.GetScaledCapsuleHalfHeight())
                )
            actor.K2_SetActorLocation(
                NewLocation=grounded, bSweep=False, bTeleport=True
            )
        mesh = None
        if (ground_location is not None or spear_config.skeletal_mesh_path
                or spear_config.animation_blueprint_class_path):
            if spear_config.mesh_component_name:
                mesh = self.game.unreal_service.get_component_by_name(
                    actor=actor,
                    component_name=spear_config.mesh_component_name,
                    uclass="USkeletalMeshComponent",
                )
            else:
                mesh = self.game.unreal_service.get_component_by_class(
                    actor=actor, uclass="USkeletalMeshComponent"
                )
            if mesh is None:
                self.game.unreal_service.destroy_actor(actor=actor)
                raise RuntimeError("Humanoid class has no skeletal mesh component")
            # Head-mounted cameras can sit inside the character while the mesh's
            # center is outside their frustum. Give animated limbs enough bounds
            # to remain visible during close first-person captures.
            mesh.SetBoundsScale(NewBoundsScale=4.0)
            if spear_config.skeletal_mesh_path:
                mesh_asset = self.game.unreal_service.load_object(
                    uclass="USkeletalMesh", name=spear_config.skeletal_mesh_path
                )
                if mesh_asset is None:
                    self.game.unreal_service.destroy_actor(actor=actor)
                    raise RuntimeError(f"Could not load humanoid mesh {spear_config.skeletal_mesh_path}")
                mesh.SetSkeletalMeshAsset(NewMesh=mesh_asset)
            if spear_config.animation_blueprint_class_path:
                anim_class = self.game.unreal_service.load_class(
                    uclass="UAnimInstance", name=spear_config.animation_blueprint_class_path
                )
                if anim_class is None:
                    self.game.unreal_service.destroy_actor(actor=actor)
                    raise RuntimeError(
                        f"Could not load AnimBP {spear_config.animation_blueprint_class_path}"
                    )
                mesh.SetAnimInstanceClass(NewClass=anim_class)
        if spear_config.animation_assets:
            status = self._get_animation_library().ConfigureAnimationAssets(
                Humanoid=actor,
                AnimationAssets=dict(spear_config.animation_assets),
                as_dict=True,
            )
            configured = animation_status_from_spear(status)
            if configured.state == "Failed":
                self.game.unreal_service.destroy_actor(actor=actor)
                raise RuntimeError(configured.error)
        transition_status = self._get_animation_library().ConfigureAnimationTransition(
            Humanoid=actor,
            TransitionSeconds=float(spear_config.anim_transition),
            as_dict=True,
        )
        configured_transition = animation_status_from_spear(transition_status)
        if configured_transition.state == "Failed":
            self.game.unreal_service.destroy_actor(actor=actor)
            raise RuntimeError(configured_transition.error)
        if ground_location is not None and mesh is not None and spear_config.ground_mesh_by_sole:
            # Navigate preserves the entry pelvis in world space. Establish the
            # stance from both skinned soles before it takes ownership. The
            # engine resolves the ankle chains and units from the actual mesh.
            try:
                if not self._get_navigation_library().GroundCarryLift(
                    Humanoid=actor, SurfaceZ=float(ground_location.get("Z", 0.0)),
                    MaxAdjustmentCm=30.0,
                ):
                    raise RuntimeError("Could not ground the navigation mesh from its soles")
            except BaseException as error:
                cleanup_all(lambda: self.game.unreal_service.destroy_actor(actor=actor), primary=error)
                raise
        elif ground_location is not None and mesh is not None:
            # Capsule grounding places the collision shape correctly, but each
            # humanoid asset can use a different mesh-to-capsule offset and a
            # different ankle/sole convention. Calibrate the rendered skeleton
            # once from its semantic foot joints; every later navigation,
            # animation queue, and interaction phase then shares this baseline.
            contact_locations = []
            for bone_name in ("left_foot", "right_foot"):
                if int(mesh.GetBoneIndex(BoneName=bone_name)) != -1:
                    contact_locations.append(self._vector_xyz(
                        mesh.GetSocketLocation(InSocketName=bone_name)))
            if contact_locations:
                ground_z = float(ground_location.get("Z", 0.0))
                current_support_z = min(item["Z"] for item in contact_locations)
                correction_z = (
                    ground_z + spear_config.ground_contact_clearance
                    - current_support_z
                )
                if abs(correction_z) > 30.0:
                    self.game.unreal_service.destroy_actor(actor=actor)
                    raise RuntimeError(
                        "Humanoid foot grounding requires an implausible mesh "
                        f"correction of {correction_z:.1f} cm"
                    )
                component_location = self._vector_xyz(
                    mesh.K2_GetComponentLocation())
                component_location["Z"] += correction_z
                mesh.K2_SetWorldLocation(
                    NewLocation=component_location,
                    bSweep=False,
                    bTeleport=True,
                )
        if spear_config.navigation_profile_path:
            try:
                profile = self.game.unreal_service.load_object(
                    uclass="UHumanoidNavigationProfile", name=spear_config.navigation_profile_path,
                )
                if profile is None or not self._get_navigation_library().SetNavigationProfile(
                    Humanoid=actor, Profile=profile,
                ):
                    raise RuntimeError(f"Could not assign navigation profile {spear_config.navigation_profile_path}")
            except BaseException as error:
                cleanup_all(lambda: self.game.unreal_service.destroy_actor(actor=actor), primary=error)
                raise
        if spear_config.locomotion_catalog_path:
            try:
                catalog = self.game.unreal_service.load_object(
                    uclass="UEgoLocomotionCatalog", name=spear_config.locomotion_catalog_path,
                )
                if catalog is None or not self._get_locomotion_library().SetLocomotionCatalog(
                    Humanoid=actor, Catalog=catalog,
                ):
                    raise RuntimeError(
                        f"Could not assign locomotion catalog {spear_config.locomotion_catalog_path} "
                        f"to {spear_config.skeletal_mesh_path or spear_config.actor_class_path}"
                    )
            except BaseException as error:
                cleanup_all(lambda: self.game.unreal_service.destroy_actor(actor=actor), primary=error)
                raise
        return self._create_humanoid(actor, config)

    def find_humanoid(self, name: str) -> Humanoid | None:
        if not name:
            raise ValueError("humanoid name cannot be empty")
        actors = self.game.unreal_service.find_actors_by_class_as_dict(
            uclass="ACharacter",
            include_unreal_name=True,
        )
        if name in actors:
            matches = [(name, actors[name])]
        else:
            matches = [
                (stable_name, actor)
                for stable_name, actor in actors.items()
                if stable_name.rsplit(":", 1)[-1] == name
            ]
        if not matches:
            return None
        if len(matches) > 1:
            stable_names = ", ".join(sorted(stable_name for stable_name, _ in matches))
            raise RuntimeError(
                f"Humanoid name {name!r} is ambiguous; use one of: {stable_names}"
            )
        stable_name, actor = matches[0]
        return self._create_humanoid(actor, HumanoidConfig(name=stable_name))

    def spawn_skeletal_replay(self, humanoid: Humanoid, path):
        """Spawn a pose-only render copy, driven by a named skeletal track."""
        from moveanyx.backend.spear.replay.profiled_pose import SpearSkeletalReplay

        return SpearSkeletalReplay(self, humanoid, path)

    def play_animation(
        self, humanoid: Humanoid, action: str, *, loop: bool = False
    ) -> AnimationStatus:
        value = self._get_animation_library().PlayAnimation(
            Humanoid=self._get_humanoid_handle(humanoid),
            ActionName=action,
            bLoop=loop,
            as_dict=True,
        )
        return animation_status_from_spear(value)

    def play_animation_async(
        self, humanoid: Humanoid, action: str, *, loop: bool = False
    ) -> AnimationStatusFuture:
        future = self._get_animation_library().call_async.PlayAnimation(
            Humanoid=self._get_humanoid_handle(humanoid),
            ActionName=action,
            bLoop=loop,
            as_dict=True,
        )
        return AnimationStatusFuture(future, animation_status_from_spear)

    def send_animation(
        self, humanoid: Humanoid, action: str, *, loop: bool = False
    ) -> None:
        self._get_animation_library().send_async.PlayAnimation(
            Humanoid=self._get_humanoid_handle(humanoid),
            ActionName=action,
            bLoop=loop,
        )

    def schedule_animations(
        self, humanoid: Humanoid, actions: Iterable[AnimationRequest]
    ) -> AnimationStatus:
        value = self._get_animation_library().ScheduleAnimations(
            Humanoid=self._get_humanoid_handle(humanoid),
            Actions=[animation_request_to_spear(action) for action in actions],
            as_dict=True,
        )
        return animation_status_from_spear(value)

    def schedule_animations_async(
        self, humanoid: Humanoid, actions: Iterable[AnimationRequest]
    ) -> AnimationStatusFuture:
        future = self._get_animation_library().call_async.ScheduleAnimations(
            Humanoid=self._get_humanoid_handle(humanoid),
            Actions=[animation_request_to_spear(action) for action in actions],
            as_dict=True,
        )
        return AnimationStatusFuture(future, animation_status_from_spear)

    def send_schedule(
        self, humanoid: Humanoid, actions: Iterable[AnimationRequest]
    ) -> None:
        self._get_animation_library().send_async.ScheduleAnimations(
            Humanoid=self._get_humanoid_handle(humanoid),
            Actions=[animation_request_to_spear(action) for action in actions],
        )

    def animation_status(self, humanoid: Humanoid) -> AnimationStatus:
        value = self._get_animation_library().GetAnimationStatus(
            Humanoid=self._get_humanoid_handle(humanoid), as_dict=True
        )
        status = animation_status_from_spear(value)
        actor = self._get_humanoid_handle(humanoid)
        mesh = self.game.unreal_service.get_component_by_class(
            actor=actor, uclass="USkeletalMeshComponent",
        )
        pelvis = self._resolve_humanoid_bone(mesh, "pelvis")
        if pelvis:
            position = mesh.GetSocketLocation(InSocketName=pelvis)
        else:
            position = actor.K2_GetActorLocation()
        return replace(status, root_location=self._vector_xyz(position))

    def animation_status_async(self, humanoid: Humanoid) -> AnimationStatusFuture:
        future = self._get_animation_library().call_async.GetAnimationStatus(
            Humanoid=self._get_humanoid_handle(humanoid), as_dict=True
        )
        return AnimationStatusFuture(future, animation_status_from_spear)

    def stop_animation(self, humanoid: Humanoid) -> AnimationStatus:
        value = self._get_animation_library().StopAnimation(
            Humanoid=self._get_humanoid_handle(humanoid), as_dict=True
        )
        return animation_status_from_spear(value)

    def stop_animation_async(self, humanoid: Humanoid) -> AnimationStatusFuture:
        future = self._get_animation_library().call_async.StopAnimation(
            Humanoid=self._get_humanoid_handle(humanoid), as_dict=True
        )
        return AnimationStatusFuture(future, animation_status_from_spear)

    def send_stop_animation(self, humanoid: Humanoid) -> None:
        self._get_animation_library().send_async.StopAnimation(
            Humanoid=self._get_humanoid_handle(humanoid)
        )

    def destroy_humanoid(self, humanoid: Humanoid) -> None:
        self._pending_interactions.pop(humanoid, None)
        self._task_interactions.pop(humanoid, None)
        actor = self._get_humanoid_handle(humanoid)
        if not self.game.unreal_service.destroy_actor(actor=actor):
            raise RuntimeError("Failed to destroy humanoid")
        self._fetch_executions.pop(humanoid, None)
        self.invalidate_humanoid(humanoid)
