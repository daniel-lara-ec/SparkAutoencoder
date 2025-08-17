package org.dmlaran

import org.apache.spark.sql.api.java.UDF1
import ai.onnxruntime._
import org.apache.spark.SparkFiles
import scala.collection.JavaConverters._
import java.util

class AutoencoderUDF
    extends UDF1[Seq[java.lang.Double], Seq[java.lang.Double]] {

  override def call(features: Seq[java.lang.Double]): Seq[java.lang.Double] = {

    val env: OrtEnvironment = OrtEnvironment.getEnvironment
    val session: OrtSession = {
      val modelPath = SparkFiles.get("encoderV2.onnx")
      env.createSession(modelPath, new OrtSession.SessionOptions())
    }

    val inputTensorData = features.map(_.toFloat).toArray
    val tensor = OnnxTensor.createTensor(
      env,
      java.nio.FloatBuffer.wrap(inputTensorData),
      Array(1L, inputTensorData.length.toLong)
    )

    val results = session.run(Map("input" -> tensor).asJava)
    val output = results.get(0).getValue.asInstanceOf[Array[Array[Float]]]

    output(0)
      .map(Float.box)
      .map(f => java.lang.Double.valueOf(f.toDouble))
      .toSeq
  }
}
