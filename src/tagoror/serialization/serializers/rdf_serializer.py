from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode, Tracer
from owlready2 import Ontology, Thing, default_world
from rdflib import Graph, URIRef

from tagoror.serialization.base_serializer import BaseSerializer


class RdfXmlSerializer(BaseSerializer):
    """
    Default implementation of BaseSerializer that serializes OWL individuals
    and ontologies into standard RDF/XML (.rdf) format.
    """

    def __init__(self, tracer: Tracer | None = None) -> None:
        self.tracer = tracer or trace.get_tracer(__name__)

    def process_ontology(self, ontology: Ontology) -> str:
        with self.tracer.start_as_current_span("serialize_ontology_to_rdf_xml") as span:
            span.set_attribute("ontology_iri", ontology.base_iri)
            span.set_attribute("ontology_name", ontology.name)
            try:
                graph = ontology.world.as_rdflib_graph()
                result = graph.serialize(format="xml")

                span.set_status(Status(status_code=StatusCode.OK))
                return result
            except Exception as error:
                span.set_status(Status(status_code=StatusCode.ERROR, description=str(error)))
                raise

    def process_individual(self, individual: Thing) -> str:
        with self.tracer.start_as_current_span("serialize_individual_to_rdf_xml") as span:
            span.set_attribute("individual_iri", individual.iri)
            span.set_attribute("individual_name", individual.name)
            try:
                subject_iri = URIRef(individual.iri)
                full_graph = default_world.as_rdflib_graph()
                individual_graph = Graph()

                for entity, relationship, target in full_graph.triples((subject_iri, None, None)):
                    individual_graph.add((entity, relationship, target))

                result = individual_graph.serialize(format="xml")
                span.set_status(Status(status_code=StatusCode.OK))
                return result
            except Exception as error:
                span.set_status(Status(status_code=StatusCode.ERROR, description=str(error)))
                raise