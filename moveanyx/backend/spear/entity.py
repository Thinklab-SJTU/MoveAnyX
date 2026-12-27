"""Generic actor resource/lifecycle/pose adapter for SPEAR."""
from ...entities import EntityPose,EntityState


class SpearEntityMixin:
    def spawn_actor(self, resource, *, location=None, rotation=None):
        resource.validate()
        if resource.kind not in {'class','box','static_mesh'}:
            raise NotImplementedError(f'SPEAR cannot spawn resource kind {resource.kind!r}')
        service=self.game.unreal_service
        class_path=resource.asset if resource.kind=='class' else '/Script/Engine.StaticMeshActor'
        cls=service.load_class(uclass='AActor',name=class_path)
        if cls is None:raise ValueError(f'Missing actor class {class_path}')
        actor=service.spawn_actor(uclass=cls,location=location or dict(X=0.,Y=0.,Z=0.),
            rotation=rotation or dict(Pitch=0.,Yaw=0.,Roll=0.))
        if actor is None:raise RuntimeError(f'Failed to spawn resource {resource}')
        try:
            if resource.kind in {'box','static_mesh'}:
                mesh=service.get_component_by_class(actor=actor,uclass='UStaticMeshComponent')
                mesh.SetMobility(NewMobility='Movable')
                asset_path='/Engine/BasicShapes/Cube.Cube' if resource.kind=='box' else resource.asset
                asset=service.load_object(uclass='UStaticMesh',name=asset_path)
                if asset is None:raise ValueError(f'Missing static mesh resource {asset_path}')
                mesh.SetStaticMesh(NewMesh=asset)
                if resource.kind=='box':
                    actor.SetActorScale3D(NewScale3D=dict(zip('XYZ',(v/100. for v in resource.size_cm))))
            actor.SetActorEnableCollision(bNewActorEnableCollision=resource.collision)
            return actor
        except BaseException:
            service.destroy_actor(actor=actor)
            raise

    def destroy_actor(self, actor):
        self.game.unreal_service.destroy_actor(actor=actor)

    def find_actor(self, name):
        actors=self.game.unreal_service.find_actors_by_class_as_dict(uclass='AActor')
        return actors.get(name)

    def _entity_actor(self, entity):
        from ...humanoid import Humanoid
        from moveanyx.interactions.model import InteractionTarget
        from ...sensor import Sensor
        if isinstance(entity,Humanoid):return self._get_humanoid_handle(entity)
        if isinstance(entity,InteractionTarget):return self._get_interaction_target_handle(entity)
        if isinstance(entity,Sensor):return self._get_sensor_handle(entity).actor
        return entity

    def entity_identity(self, entity):
        return self._entity_actor(entity).uobject

    def get_entity_pose(self, entity):
        actor=self._entity_actor(entity)
        position=actor.K2_GetActorLocation();rotation=actor.K2_GetActorRotation()
        def field(value,key):return float(value.get(key.lower(),value.get(key,0.)))
        return EntityPose(*(field(position,k) for k in ('X','Y','Z')),
            *(field(rotation,k) for k in ('Pitch','Yaw','Roll')))

    def set_entity_pose(self, entity, pose):
        pose.validate()
        self._entity_actor(entity).K2_SetActorLocationAndRotation(NewLocation=pose.location,
            NewRotation=pose.rotation,bSweep=False,bTeleport=True)

    def get_entity_state(self, entity):
        actor=self._entity_actor(entity)
        return EntityState(self.get_entity_pose(actor),
            not bool(actor.get_property_value('bHidden',as_value=True)),
            bool(actor.get_property_value('bActorEnableCollision',as_value=True)))

    def set_entity_state(self, entity, *, visible=None, collision=None):
        actor=self._entity_actor(entity)
        if visible is not None:actor.SetActorHiddenInGame(bNewHidden=not visible)
        if collision is not None:actor.SetActorEnableCollision(bNewActorEnableCollision=collision)
